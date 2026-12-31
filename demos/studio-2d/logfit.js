/* Logistic regression, step by step: from a score to a probability, likelihood and cross-entropy,
 * the gradient (p - y) x, gradient-descent training with one and two inputs, why not squared error, a prior (MAP), calibration.
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * Every number is recomputed from the current points. Probabilities, losses, gradients, gradient-descent
 * paths and the fitted weights were checked against NumPy and scikit-learn.
 * URL hash: #step=N, #data=students|overlap|separable|empty, #lam=.. (L2 strength).
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "Steeper or flatter: what w does": "$w$ is the weight, $b$ the bias, and $\\Rightarrow$ means “therefore”.",
  "A score, squashed into a probability": "$x$ is the input, $w$ the weight, $b$ the bias, $p$ the probability of passing, and $e \\approx 2.718$.",
  "The score is a log-odds": "$z$ is the score, $p$ the probability of passing, $w$ the weight, and $\\log$ the natural logarithm.",
  "The decision boundary": "$p$ is the probability of passing, $z$ the score, $w$ the weight and $b$ the bias. $\\iff$ means “exactly when”.",
  "How likely is what actually happened?": "$x_i$ and $y_i$ are the hours and the label of student $i$. $P(y_i \\mid x_i)$ is the probability that the model gives to this label, and $p_i$ the probability of passing.",
  "The likelihood of all the data": "$\\mathcal L$ is the likelihood, and $\\prod_i$ means “multiply over all students”.",
  "Cross-entropy = negative mean log-likelihood": "$n$ is the number of students, $y_i$ the label of student $i$, $p_i$ the probability of passing, and $\\mathcal L$ the likelihood.",
  "What one prediction costs": "$\\log$ is the natural logarithm.",
  "The slope of the sigmoid": "$\\sigma$ is the sigmoid, $\\sigma'$ its derivative, $z$ the score, and $\\partial$ marks a partial derivative.",
  "The chain rule: ∂ℓ/∂z = p − y": "$z$ is the score, $p$ the probability of passing, $y$ the label (1 or 0), and $\\sigma'$ the derivative of the sigmoid.",
  "The gradient": "$L$ is the cross-entropy, $p_i$ the probability and $y_i$ the label of student $i$. $\\hat y_i$ is the prediction of linear regression, and $\\sum_i$ adds up over all students.",
  "Training: the first step from zero": "$L$ is the cross-entropy, $y_i$ the label of student $i$, $\\eta$ the learning rate, and $\\leftarrow$ means “is replaced by”.",
  "Two inputs: the boundary is a line": "$\\mathbf w$ is the list of the weights and $\\mathbf x_i$ the list of the inputs of student $i$. $\\nabla_{\\mathbf w} L$ is the list of the derivatives of the loss for all weights, and $p_i - y_i$ is prediction minus label.",
  "Why not squared error?": "$p$ is the probability, $y$ the label, $z$ the score, and $\\ell$ the cross-entropy of one example.",
  "A prior keeps the weights finite (MAP)": "$L$ is the cross-entropy, $\\lambda$ the strength of the penalty, and $n$ the number of students.",
};
function LogfitDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  var STUDENTS = [[1, 0], [2, 0], [3, 1], [4, 0], [5, 1], [6, 1]];
  var PRESETS = {
    students: { label: "Six students (the running example)", make: function () { return STUDENTS.map(function (p) { return p.slice(); }); } },
    overlap: { label: "40 students, overlapping", make: function () {
      var r = lcg(5), d = []; for (var i = 0; i < 40; i++) { var x = Math.round((0.3 + 6.4 * r()) * 10) / 10; d.push([x, r() < sig(1.3 * (x - 3.4)) ? 1 : 0]); } return d; } },
    separable: { label: "Separable: everyone above 3.5 h passed", make: function () { return [[1, 0], [2, 0], [3, 0], [4, 1], [5, 1], [6, 1]]; } },
    empty: { label: "Empty: tap to add your own", make: function () { return []; } },
  };
  // twelve students with two inputs: hours revised, hours slept, passed
  var TWO = [[1, 7, 0], [1.5, 9, 0], [2, 5, 0], [2, 8, 1], [3, 4, 0], [3, 7, 1], [4, 5, 0], [4, 8, 1], [4.5, 6.5, 0], [5, 4, 0], [5, 6, 1], [6, 5, 1]];
  var hash = U.readHash();
  var dataKey = PRESETS[hash.data] ? hash.data : "students";
  var data = PRESETS[dataKey].make();
  var GUESS = { w: 1, b: -3.5 };
  var lam = isFinite(parseFloat(hash.lam)) ? Math.max(0, parseFloat(hash.lam)) : 0;
  var hand = { w: GUESS.w, b: GUESS.b };
  var undo = [];

  /* ---------- the maths ---------- */
  function sig(z) { return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)); }
  // cost of one example, from its score counted positive on the correct side
  function costOf(z) { return z > 0 ? Math.log(1 + Math.exp(-z)) : -z + Math.log(1 + Math.exp(z)); }
  function loss(d, w, b, lm) {          // mean cross-entropy + (lm / 2) w^2
    if (!d.length) return 0;
    var s = 0; d.forEach(function (p) { var z = w * p[0] + b; s += p[1] ? costOf(z) : costOf(-z); });
    return s / d.length + 0.5 * (lm || 0) * w * w;
  }
  function grad(d, w, b, lm) {
    var gw = 0, gb = 0, n = d.length || 1;
    d.forEach(function (p) { var e = sig(w * p[0] + b) - p[1]; gw += e * p[0]; gb += e; });
    return [gw / n + (lm || 0) * w, gb / n];
  }
  // Newton's method for the (regularised) maximum-likelihood fit; flags data a straight boundary separates
  function fit(d, lm) {
    if (d.length < 2) return null;
    var has0 = d.some(function (p) { return !p[1]; }), has1 = d.some(function (p) { return p[1]; });
    if (!has0 || !has1) return null;
    var x0s = d.filter(function (p) { return !p[1]; }).map(function (p) { return p[0]; }), x1s = d.filter(function (p) { return p[1]; }).map(function (p) { return p[0]; });
    var lo0 = Math.min.apply(null, x0s), hi0 = Math.max.apply(null, x0s), lo1 = Math.min.apply(null, x1s), hi1 = Math.max.apply(null, x1s);
    if (Math.min(lo0, lo1) === Math.max(hi0, hi1)) return null;                  // everyone has the same hours: w and b cannot be told apart
    var sep = !(lm > 0) && (hi0 <= lo1 || hi1 <= lo0);                           // some boundary leaves nobody on the wrong side
    var w = 0, b = 0, it, n = d.length;
    for (it = 0; it < 200; it++) {
      var g = grad(d, w, b, lm), hww = lm || 0, hwb = 0, hbb = 0;
      d.forEach(function (p) { var q = sig(w * p[0] + b), v = q * (1 - q) / n; hww += v * p[0] * p[0]; hwb += v * p[0]; hbb += v; });
      hbb += 1e-12; var det = hww * hbb - hwb * hwb;
      if (det < 1e-300) break;
      var dw = (hbb * g[0] - hwb * g[1]) / det, db = (hww * g[1] - hwb * g[0]) / det;
      var stp = 1, L0 = loss(d, w, b, lm);
      while (stp > 1e-4 && loss(d, w - stp * dw, b - stp * db, lm) > L0 + 1e-15) stp /= 2;
      w -= stp * dw; b -= stp * db;
      if (Math.abs(w) > 60) break;
      if (Math.hypot(g[0], g[1]) < 1e-12) break;
    }
    return { w: w, b: b, L: loss(d, w, b, lm), sep: sep, x0: -b / w, iters: it };
  }
  var TOL = 1e-4, MAXSTEPS = 20000;
  function run(d, lm, eta, w0, b0, n) {
    var w = w0, b = b0, path = [], status = "running", lim = n === "conv" ? MAXSTEPS : n;
    for (var t = 0; ; t++) {
      var g = grad(d, w, b, lm), L = loss(d, w, b, lm);
      path.push({ t: t, w: w, b: b, gw: g[0], gb: g[1], L: L });
      if (!isFinite(L) || L > 1e6) { status = "diverged"; break; }
      if (Math.hypot(g[0], g[1]) < TOL) { status = "converged"; break; }
      if (t >= lim) { status = t >= MAXSTEPS ? "max" : "running"; break; }
      w -= eta * g[0]; b -= eta * g[1];
    }
    return { path: path, status: status };
  }

  // four walks from the corners of the map (step 15), with a rate below 1 / (largest possible curvature), so no walk zig-zags
  var CORNERS = [[0, 0], [3.6, -1.5], [-0.6, -10.5], [3.6, -11.5]];
  function walks(d, lm) {
    var n = d.length, a = 0, m = 0; d.forEach(function (p) { a += p[0] * p[0] / n; m += p[0] / n; });
    var top = ((a + 1) / 2 + Math.sqrt((a - 1) * (a - 1) / 4 + m * m)) / 4 + (lm || 0);
    return CORNERS.map(function (c) { return run(d, lm, 1 / top, c[0], c[1], "conv"); });
  }

  // two inputs, centred: gradient descent on the mean cross-entropy; returns [w1, w2, b] after every step
  function run2(d, eta, steps) {
    var n = d.length, m1 = 0, m2 = 0; d.forEach(function (p) { m1 += p[0] / n; m2 += p[1] / n; });
    var w = [0, 0, 0], P = [w];
    for (var t = 0; t < steps; t++) { var g = [0, 0, 0]; d.forEach(function (p) { var u = p[0] - m1, v = p[1] - m2, e = (sig(w[0] * u + w[1] * v + w[2]) - p[2]) / n; g[0] += e * u; g[1] += e * v; g[2] += e; }); w = [w[0] - eta * g[0], w[1] - eta * g[1], w[2] - eta * g[2]]; P.push(w); }
    return { m: [m1, m2], path: P };
  }
  function loss2(d, R, w) { var s = 0; d.forEach(function (p) { var z = w[0] * (p[0] - R.m[0]) + w[1] * (p[1] - R.m[1]) + w[2]; s += p[2] ? costOf(z) : costOf(-z); }); return s / d.length; }
  // calibration: 4,000 new students, hours uniform in 0..7, true p = sigma(1.2 (x - 3.5)); the model multiplies the true score by k
  var CAL = null;
  function calib(k) {
    if (!CAL) { var u = lcg(11), q = []; for (var i = 0; i < 4000; i++) { var x = 7 * u(); q.push([1.2 * (x - 3.5), u() < sig(1.2 * (x - 3.5)) ? 1 : 0]); } CAL = q; }
    var B = [], L = 0, ok = 0; for (var j = 0; j < 10; j++) B.push([0, 0, 0]);
    CAL.forEach(function (c) { var z = k * c[0], p = sig(z), b = B[Math.min(9, Math.floor(p * 10))]; b[0]++; b[1] += p; b[2] += c[1]; L += c[1] ? costOf(z) : costOf(-z); ok += (z >= 0) === (c[1] === 1) ? 1 : 0; });
    return { bins: B.map(function (b) { return b[0] ? [b[1] / b[0], b[2] / b[0], b[0]] : null; }), L: L / CAL.length, acc: ok / CAL.length };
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
  function exact(v, k) { return Math.abs(v - parseFloat(f(v, k))) < 1e-9; }
  function rel(v, k) { return (exact(v, k) ? "= " : "≈ ") + f(v, k); }              // for texts
  function teq(v, k) { return (exact(v, k) ? "= " : "\\approx ") + f(v, k); }       // for formulas
  function minus(s) { return String(s).replace(/(^|[\s(>])-(?=\d)/g, "$1−"); }   // a real minus sign in texts, tables and labels
  function list(a) { return a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]; }
  function sci(v) { return v.toExponential(3).replace(/e([+-])(\d+)/, function (s, a, b) { return "\\times 10^{" + (a === "-" ? "-" : "") + b + "}"; }); }
  function fp(v, k) { var s = f(v, k); return v < 0 && s !== "0" ? "(" + s + ")" : s; }
  function sgn(v, k) { var s = f(Math.abs(v), k); return (v < 0 ? "- " : "+ ") + s; }
  function zTex(w, b) { return f(w) + "\\,x " + sgn(b); }

  /* ---------- layout ---------- */
  app.innerHTML =
    '<div id="lg-bar"></div>' +
    '<div class="lg-main">' +
    '  <div class="lg-plotbox"><svg id="lg-plot" viewBox="0 0 540 380" role="img" aria-label="Pass or fail against hours revised, with the predicted probability curve"></svg>' +
    '    <div class="st-legend" id="lg-legend"></div>' +
    '    <svg id="lg-side" viewBox="0 0 420 250" role="img" aria-label="Second plot of the step"></svg>' +
    '    <div class="lg-btns" id="lg-ctl"></div><div class="lg-out" id="lg-out"></div></div>' +
    '  <div class="lg-exp"><div id="lg-card"></div></div>' +
    '</div>' +
    '<div class="st-sec" id="lg-play"><h2>Train it yourself</h2>' +
    '  <p>Move the sliders or <b>tap the map</b> to try any curve and watch the cross-entropy. Then let gradient descent train, from w = 0, b = 0 or from the curve you chose. Under <b>Your own data</b> you can add students.</p>' +
    '  <div class="st-cols"><div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label">Weight w</span><input type="range" id="lg-w" min="-1" max="4" step="0.01"><span class="s2d-val" id="lg-wv"></span></div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label">Bias b</span><input type="range" id="lg-b" min="-12" max="3" step="0.01"><span class="s2d-val" id="lg-bv"></span></div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label">Prior λ (L2)</span><input type="range" id="lg-lam" min="0" max="100" step="1"><span class="s2d-val" id="lg-lamv"></span></div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label">Learning rate η</span><input type="range" id="lg-eta" min="0" max="100" step="1"><span class="s2d-val" id="lg-etav"></span></div>' +
    '    <div class="s2d-row"><label>Start <select id="lg-start"><option value="zero">at w = 0, b = 0</option><option value="here">at my curve</option></select></label></div><div class="s2d-row"><button type="button" id="lg-conv">▶ Train</button><button type="button" id="lg-step">One step</button><button type="button" id="lg-ten">100 steps</button><button type="button" id="lg-best">Show the best fit</button><button type="button" id="lg-guess">Back to the guess</button></div>' +
    '    <div class="s2d-stats" id="lg-score"></div>' +
    '    <svg id="lg-mini" viewBox="0 0 320 190" class="lg-small" role="img" aria-label="Your data and your curve; tap to add a student"></svg>' +
    '    <svg id="lg-bars" viewBox="0 0 320 130" class="lg-small" aria-label="Loss of every example"></svg>' +
    '  </div><div>' +
    '    <canvas id="lg-map" width="360" height="300" class="lg-map" aria-label="Contour map of the cross-entropy over w and b"></canvas>' +
    '    <div class="st-hint" id="lg-mapax"></div><div class="st-hint" id="lg-maphint"></div>' +
    '  </div></div></div>' +
    '<div class="st-sec"><h2>Your own data</h2>' +
    '  <div class="s2d-row"><span class="s2d-label">Data</span><select id="lg-data"></select>' +
    '    <label><input type="checkbox" id="lg-add" checked> Tap to add a student</label></div>' +
    '  <div class="s2d-row"><button type="button" id="lg-undo">Undo</button><button type="button" id="lg-reset">Reset data</button>' +
    '    <span class="st-hint">Tap the small picture above the middle line for a pass, below it for a fail. The numbers in most steps are recomputed for your data.</span></div>' +
    '</div>';
  var svg = app.querySelector("#lg-plot"), card = app.querySelector("#lg-card"), sel = app.querySelector("#lg-data");
  Object.keys(PRESETS).forEach(function (k) { var o = document.createElement("option"); o.value = k; o.textContent = PRESETS[k].label; sel.appendChild(o); });
  sel.value = dataKey;
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  var COL = { pass: "#1d4ed8", fail: "#b42318", fit: "#16a34a", hand: "#d97706", lin: "#7b8794", bar: "#16a34a", ink: "#1f2933", muted: "#7b8794", grid: "#e4e7eb" };

  /* ---------- view ---------- */
  var PW = 540, PH = 380, ML = 50, MR = 14, MT = 16, MB = 42, view = { x0: 0, x1: 7 };
  function setSize() {
    var narrow = app.clientWidth < 560, pw = narrow ? 420 : 540, ph = narrow ? 360 : 380;
    if (pw === PW && ph === PH) return false;
    PW = pw; PH = ph; svg.setAttribute("viewBox", "0 0 " + PW + " " + PH); return true;
  }
  window.addEventListener("resize", function () { if (setSize()) drawPlot(); });
  function setView() {
    var xs = data.map(function (p) { return p[0]; });
    view = { x0: 0, x1: 7 };
    if (xs.length) { var mx = Math.max.apply(null, xs), mn = Math.min.apply(null, xs); if (mx > 6.6) view.x1 = Math.ceil(mx + 0.5); if (mn < 0) view.x0 = Math.floor(mn - 0.5); }
  }
  var Y0 = -0.12, Y1 = 1.12;
  function X(x) { return ML + (x - view.x0) / (view.x1 - view.x0) * (PW - ML - MR); }
  function Y(y) { return PH - MB - (y - Y0) / (Y1 - Y0) * (PH - MT - MB); }
  function invX(px) { return view.x0 + (px - ML) / (PW - ML - MR) * (view.x1 - view.x0); }
  function invY(py) { return Y0 + (PH - MB - py) / (PH - MT - MB) * (Y1 - Y0); }

  /* ---------- the steps ---------- */
  var F = null, show = {};
  function tbl(cols, rows, sumRow) {
    var n = rows.length, sh = rows, cut = false;
    if (n > 8) { sh = rows.slice(0, 6); cut = true; }
    var h = '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>";
    sh.forEach(function (r) { h += "<tr>" + r.map(function (c) { return "<td>" + minus(c) + "</td>"; }).join("") + "</tr>"; });
    if (cut) h += "<tr>" + cols.map(function () { return "<td>⋮</td>"; }).join("") + "</tr>";
    if (sumRow) h += '<tr class="sum">' + sumRow.map(function (c) { return "<td>" + minus(c) + "</td>"; }).join("") + "</tr>";
    return h + "</table></div>" + (cut ? '<div class="st-hint">Showing 6 of ' + n + " rows; the sums use all of them.</div>" : "");
  }
  function cls(v) { return v > 1e-12 ? "st-pos" : v < -1e-12 ? "st-neg" : ""; }
  function span(v, k) { return '<span class="' + cls(v) + '">' + f(v, k) + "</span>"; }
  function lossCurvesSvg() {   // loss of one example with label 1 against its score z: cross-entropy and squared error
    var W = 300, H = 150, ml = 30, mb = 24, mt = 8, mr = 8, z0 = -6, z1 = 4;
    function x(z) { return ml + (z - z0) / (z1 - z0) * (W - ml - mr); } function y(v) { return H - mb - v / 6.5 * (H - mt - mb); }
    var ce = "", se = "";
    for (var k = 0; k <= 100; k++) { var z = z0 + k / 100 * (z1 - z0), p = sig(z); ce += (k ? "L" : "M") + x(z).toFixed(1) + "," + y(Math.min(6.5, -Math.log(p))).toFixed(1); se += (k ? "L" : "M") + x(z).toFixed(1) + "," + y(6 * (1 - p) * (1 - p)).toFixed(1); }
    return '<svg viewBox="0 0 ' + W + " " + H + '" class="lg-small" role="img" aria-label="Cross-entropy and squared error for one example with label 1">' +
      '<rect x="' + ml + '" y="' + mt + '" width="' + (W - ml - mr) + '" height="' + (H - mt - mb) + '" fill="#fcfcfd" stroke="#cbd2d9"/>' +
      [-6, -4, -2, 0, 2, 4].map(function (z) { return '<text x="' + x(z) + '" y="' + (H - mb + 13) + '" font-size="10" fill="#7b8794" text-anchor="middle">' + z + "</text>"; }).join("") +
      '<text x="' + (W / 2) + '" y="' + (H - 2) + '" font-size="10.5" fill="#1f2933" text-anchor="middle">score z of an example whose label is 1</text>' +
      '<path d="' + ce + '" fill="none" stroke="#1d4ed8" stroke-width="2.2"/><path d="' + se + '" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5 3"/>' +
      '<line x1="' + x(0.2) + '" x2="' + x(0.9) + '" y1="' + y(5.9) + '" y2="' + y(5.9) + '" stroke="#1d4ed8" stroke-width="2.2"/><text x="' + x(1.0) + '" y="' + (y(5.9) + 4) + '" font-size="10.5" fill="#1d4ed8" font-weight="700">cross-entropy</text>' +
      '<line x1="' + x(0.2) + '" x2="' + x(0.9) + '" y1="' + y(4.9) + '" y2="' + y(4.9) + '" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5 3"/><text x="' + x(1.0) + '" y="' + (y(4.9) + 4) + '" font-size="10.5" fill="#d97706" font-weight="700">6 × (1 − p)²</text></svg>';
  }

  function getSteps() {
    F = fit(data, lam);
    var n = data.length, st = [];
    if (n < 2 || !F) {
      st.push({ phase: "d", title: "Add some students", text: "Tap the small picture under <b>Train it yourself</b> to add students: above the middle line for a pass, below it for a fail. You need at least one pass and one fail, with different hours.", show: {} });
      return st;
    }
    var xs = data.map(function (p) { return p[0]; }), ys = data.map(function (p) { return p[1]; });
    var w = GUESS.w, b = GUESS.b, z = xs.map(function (x) { return w * x + b; }), p = z.map(sig);
    var lik = p.map(function (q, i) { return ys[i] ? q : 1 - q; }), nll = lik.map(function (q) { return -Math.log(q); });
    var prod = lik.reduce(function (a, q) { return a * q; }, 1), sumLog = lik.reduce(function (a, q) { return a + Math.log(q); }, 0);
    var L = loss(data, w, b, 0), g = grad(data, w, b, 0);
    var nPass = ys.filter(function (y) { return y; }).length;
    // least-squares line on the 0/1 labels (step 1)
    var xm = xs.reduce(function (a, v) { return a + v; }, 0) / n, ym = nPass / n, sxy = 0, sxx = 0;
    xs.forEach(function (x, i) { sxy += (x - xm) * (ys[i] - ym); sxx += (x - xm) * (x - xm); });
    var lw = sxx ? sxy / sxx : 0, lb = ym - lw * xm;
    var x0 = -b / w, pred = xs.map(function (x) { return x >= x0 ? 1 : 0; }), correct = pred.filter(function (q, i) { return q === ys[i]; }).length;
    var R0 = firstStep(), Rc = run(data, lam, 0.5, 0, 0, "conv"), lastc = Rc.path[Rc.path.length - 1];
    var PICK = xs.slice(0, 6).map(function (x, i) { return [i, String(i + 1)]; });
    var i4 = Math.min(3, n - 1), z4 = z[i4], p4 = p[i4];
    var isStudents = JSON.stringify(data) === JSON.stringify(STUDENTS);
    var short = []; lik.forEach(function (q, i) { if (q < 0.5 - 1e-12) short.push(i); });
    var lo = lw * view.x0 + lb, hi = lw * view.x1 + lb, outside = Math.min(lo, hi) < 0 || Math.max(lo, hi) > 1;
    var shortText = !short.length ? "Here no bar is shorter than one half: the guess expected what happened." :
      short.length === 1 ? "Student " + (short[0] + 1) + " gets a short bar: the guess expected the opposite." :
      short.length > 6 ? short.length + " students get short bars: the guess expected the opposite." :
      "Students " + list(short.map(function (i) { return i + 1; })) + " get short bars: the guess expected the opposite.";
    var shortCost = !short.length ? "" : short.length === 1 ? " (the short bar costs " + f(nll[short[0]], 3) + ")" :
      short.length > 6 ? " (the " + short.length + " short bars cost most)" : " (the short bars cost " + list(short.map(function (i) { return f(nll[i], 3); })) + ")";

    st.push({ phase: "d", title: "Pass or fail: a yes/no target",
      text: (isStudents ? "Six students: hours of revision $x$ and whether they passed ($y = 1$) or failed ($y = 0$). " : n + " students: hours $x$ and pass ($y = 1$) or fail ($y = 0$). ") +
        "We want the <b>probability</b> of passing for any number of hours. A straight line fitted to the 0/1 labels (grey) is the obvious first try, but it is not a probability: it predicts " + minus(f(lo, 2)) + " at " + minus(f(view.x0)) + " h and " + minus(f(hi, 2)) + " at " + f(view.x1) + " h" + (outside ? ", outside the range from 0 to 1" : "") + ", and nothing keeps a line between 0 and 1.",
      html: tbl(["i", "hours x", "passed y"], xs.map(function (x, i) { return [i + 1, f(x), ys[i]]; })),
      show: { lin: { w: lw, b: lb } } });
    st.push({ phase: "d", title: "A score, squashed into a probability",
      text: "Keep the straight line, but call its output a <b>score</b> $z = wx + b$ and squash it with the <b>sigmoid</b> $\\sigma(z) = 1/(1 + e^{-z})$. Large positive scores give probabilities near 1, large negative ones near 0, and $z = 0$ gives exactly 0.5. Our first guess: $w = " + f(w) + "$, $b = " + f(b) + "$ (orange curve).",
      tex: ["z = " + zTex(w, b) + ", \\qquad p = \\sigma(z) = \\frac{1}{1 + e^{-z}}", "\\sigma(" + f(z[i4]) + ") = \\frac{1}{1 + e^{" + f(-z[i4]) + "}} " + teq(p[i4])],
      html: tbl(["i", "x", "z = wx + b", "p = σ(z)"], xs.map(function (x, i) { return [i + 1, f(x), f(z[i]), f(p[i])]; })),
      show: { curve: "guess" } });
    st.push({ phase: "d", title: "Steeper or flatter: what w does",
      text: "Turn the weight $w$ and keep the boundary at 3.5 hours. A small $w$ gives a hesitant curve, a large $w$ almost a switch, and a negative $w$ would mean that revision hurts. The bias $b$ shifts the curve: with a fixed $w$, the point where $p = 0.5$ lies at $-b/w$.",
      tex: ["b = -3.5\\,w \\ \\Rightarrow\\ -\\frac{b}{w} = 3.5"],
      ctl: { label: "w", vals: [[-1, "−1"], [0.3, "0.3"], [1, "1"], [3, "3"], [10, "10"]], def: 3, again: "▶ Sweep w" },
      show: function (v) { return { params: { w: v, b: -3.5 * v }, sweep: [0, v], anim: 1500, bnd: true, col: COL.hand }; },
      read: function (v) { return "w = " + v + ": a student with 4.5 hours gets p ≈ <b>" + sig(v).toFixed(v > 5 ? 5 : 3) + "</b>, one with 2.5 hours " + sig(-v).toFixed(v > 5 ? 5 : 3) + "."; } });
    st.push({ phase: "d", title: "The score is a log-odds",
      text: "What does the score mean? <b>Odds</b> of 4 to 1 mean that passing is four times as probable as failing. Solve $p = \\sigma(z)$ for $z$: the score is the logarithm of the odds. So logistic regression assumes that the log-odds are a straight line. Every extra hour adds $w$ to the score and <b>multiplies the odds by $e^w$</b>.",
      tex: ["z = \\log\\frac{p}{1 - p}", "\\frac{\\text{odds}(x + 1)}{\\text{odds}(x)} = e^{w} = e^{1} \\approx 2.718"],
      ctl: { label: "hours", vals: [1, 2, 3, 4, 5, 6].map(function (a) { return [a, String(a)]; }), def: 5 },
      show: function (a) { return { curve: "guess", mark: a, side: { type: "odds", x: a } }; },
      read: function (a) { var q = a - 3.5; return a + (a === 1 ? " hour: score " : " hours: score ") + f(q) + ", odds e<sup>" + f(q) + "</sup> ≈ <b>" + f(Math.exp(q), 3) + "</b> to 1, probability " + f(sig(q), 3); } });
    st.push({ phase: "d", title: "The decision boundary",
      text: "To make a yes/no prediction, say “pass” when $p \\ge 0.5$. Because $\\sigma$ only increases, this is the same as $z \\ge 0$, i.e. $x \\ge -b/w = " + f(x0, 3) + "$ hours. The boundary is where the score is zero: a single point here, a straight line with two inputs, a plane with three. Logistic regression is a <b>linear classifier</b> that also says how sure it is. This guess gets " + correct + " of " + n + " right.",
      tex: ["p \\ge 0.5 \\iff z \\ge 0 \\iff x \\ge -\\frac{b}{w} = " + f(x0, 3)],
      html: tbl(["i", "x", "p", "predict", "actual"], xs.map(function (x, i) { return [i + 1, f(x), f(p[i]), pred[i], (pred[i] === ys[i] ? "" : "✗ ") + ys[i]]; })),
      show: { curve: "guess", bnd: true } });
    st.push({ phase: "l", title: "How likely is what actually happened?",
      text: "Judge the curve by the probability it gave to what <b>really happened</b>: $p_i$ for a student who passed, $1 - p_i$ for one who failed. The green bars show these numbers. A good model gives every example a tall bar. " + shortText,
      tex: ["P(y_i \\mid x_i) = p_i^{\\,y_i}\\,(1 - p_i)^{1 - y_i} = \\begin{cases} p_i & y_i = 1 \\\\ 1 - p_i & y_i = 0 \\end{cases}"],
      html: tbl(["i", "y", "p", "P(actual)"], xs.map(function (x, i) { return [i + 1, ys[i], f(p[i]), f(lik[i])]; })),
      show: { curve: "guess", lik: true } });
    st.push({ phase: "l", title: "The likelihood of all the data",
      text: "If the students are independent, the probability of the whole data set is the <b>product</b> of the bars: the <b>likelihood</b>. " + (n <= 8 ? "Here it is about " + (prod < 0.001 ? "$" + sci(prod) + "$" : f(prod, 4)) + "." : "") + " Products of many numbers below 1 become tiny, so we take the logarithm, which turns the product into a sum and does not change where the maximum is. <b>Maximum likelihood</b>: choose $w$ and $b$ that make this as large as possible.",
      tex: [(n <= 6 ? "\\begin{aligned} \\mathcal L &\\approx " + lik.slice(0, 3).map(function (q) { return f(q, 4); }).join(" \\times ") + (n > 3 ? " \\\\ &\\quad \\times " + lik.slice(3).map(function (q) { return f(q, 4); }).join(" \\times ") : "") + " \\\\ &\\approx " + (prod < 0.001 ? sci(prod) : f(prod, 4)) + " \\end{aligned}" : "\\mathcal L = \\textstyle\\prod_i P(y_i \\mid x_i) \\approx " + sci(prod)),
        "\\log \\mathcal L = \\textstyle\\sum_i \\log P(y_i \\mid x_i) " + teq(sumLog)],
      show: { curve: "guess", lik: true } });
    st.push({ phase: "l", title: "Cross-entropy = negative mean log-likelihood",
      text: "Flip the sign and average: maximising the likelihood is the same as <b>minimising</b> the <b>binary cross-entropy</b> $L$. Each example costs $-\\log$ of its bar: almost nothing when the model was confident and right, a lot when it was confident and wrong" + shortCost + ". The bars under <b>Train it yourself</b> show these costs.",
      tex: ["L = -\\frac{1}{n}\\sum_{i=1}^{n} \\big[ y_i \\log p_i + (1 - y_i) \\log(1 - p_i) \\big]", "L = -\\frac{\\log \\mathcal L}{" + n + "} \\approx \\frac{" + f(-sumLog) + "}{" + n + "} " + teq(L)],
      html: tbl(["i", "P(actual)", "−log P"], xs.map(function (x, i) { return [i + 1, f(lik[i]), f(nll[i])]; }), ["sum", "", f(-sumLog)]),
      show: { curve: "guess", lik: true } });
    st.push({ phase: "l", title: "What one prediction costs",
      text: "The cost $-\\log P$ of a single student against the probability $P$ given to the truth. Full certainty in the right answer costs nothing. A coin flip costs $\\log 2 \\approx 0.693$. Towards $P = 0$ the cost grows without limit: whoever says “impossible” and is wrong pays any price. The dashed line counts only right or wrong. It is flat almost everywhere, so it gives gradient descent no direction.",
      tex: ["-\\log 0.99 \\approx 0.0101, \\qquad -\\log 0.01 \\approx 4.6052"],
      ctl: { label: "P given to the truth", vals: [0.99, 0.8, 0.5, 0.2, 0.01].map(function (a) { return [a, String(a)]; }), def: 0.2 },
      show: function (a) { return { hidePlane: true, side: { type: "cost", p: a } }; },
      read: function (a) { return "P = " + a + ": cost <b>" + f(-Math.log(a), 3) + "</b>, " + (a > 0.5 ? "predicted correctly" : a < 0.5 ? "predicted wrongly" : "exactly on the boundary"); } });
    st.push({ phase: "g", title: "The slope of the sigmoid",
      text: "To improve $w$ and $b$ by gradient descent we need $\\partial L/\\partial w$ and $\\partial L/\\partial b$. Start with the sigmoid itself: its derivative can be written with $\\sigma$ alone. It is largest (0.25) at $z = 0$ and almost zero far out, where the curve is flat.",
      tex: ["\\sigma'(z) = \\frac{e^{-z}}{(1 + e^{-z})^2} = \\frac{1}{1 + e^{-z}} \\cdot \\frac{e^{-z}}{1 + e^{-z}} = \\sigma(z)\\,\\big(1 - \\sigma(z)\\big)",
        "\\sigma'(" + f(z4) + ") \\approx " + f(p4) + " \\times " + f(1 - p4) + " " + teq(p4 * (1 - p4))],
      ctl: { label: n > 6 ? "student (the first six)" : "student", vals: PICK, def: i4 },
      show: function (k) { return { curve: "guess", tan: k }; },
      read: function (k) { return "Student " + (k + 1) + ": z = " + f(z[k]) + ", slope " + f(p[k], 3) + " × " + f(1 - p[k], 3) + " ≈ <b>" + f(p[k] * (1 - p[k])) + "</b>"; } });
    st.push({ phase: "g", title: "The chain rule: ∂ℓ/∂z = p − y",
      text: "For one example the loss is $\\ell = -[y \\log p + (1 - y)\\log(1 - p)]$ with $p = \\sigma(z)$. The chain rule multiplies $\\partial \\ell/\\partial p$ by $\\sigma'(z) = p(1 - p)$, and almost everything cancels: the derivative with respect to the score is simply <b>prediction minus label</b>. Positive means the score was too high, negative too low.",
      tex: ["\\frac{\\partial \\ell}{\\partial z} = \\Big( -\\frac{y}{p} + \\frac{1 - y}{1 - p} \\Big)\\, p(1 - p) = -y(1 - p) + (1 - y)\\,p = p - y"],
      html: tbl(["i", "p", "y", "p − y"], xs.map(function (x, i) { return [i + 1, f(p[i]), ys[i], span(p[i] - ys[i])]; })),
      ctl: { label: n > 6 ? "student (the first six)" : "student", vals: PICK, def: Math.min(2, n - 1), again: "▶ Forward and back" },
      show: function (k) { return { curve: "guess", err: true, anim: 3500, side: { type: "chain", x: xs[k], y: ys[k], z: z[k], p: p[k], k: k + 1 } }; },
      read: function (k) { var y = ys[k], a = y ? -1 / p[k] : 1 / (1 - p[k]); return "Student " + (k + 1) + ": " + f(a) + " × " + f(p[k] * (1 - p[k])) + " ≈ <b>" + f(p[k] - y) + "</b> = p − y"; } });
    st.push({ phase: "g", title: "The gradient",
      text: "One more chain-rule step: $z = wx + b$, so $\\partial z/\\partial w = x$ and $\\partial z/\\partial b = 1$. Averaging over the examples gives the gradient — the same form as for linear regression in 03-02, with $p_i$ in place of $\\hat y_i$ and without the factor 2. At the guess: " + (Math.abs(g[0]) < 0.02 && Math.abs(g[1]) < 0.02 ? "both are close to zero: the guess is already near the best fit." : Math.abs(g[0]) > 1e-9 && Math.abs(g[1]) > 1e-9 ? "these numbers say which way to move $w$ and $b$." : Math.abs(g[1]) > 1e-9 ? "the number for $b$ says which way to move it; the one for $w$ is zero, so $w$ stays for now." : "the number for $w$ says which way to move it; the one for $b$ is zero, so $b$ stays for now."),
      tex: ["\\frac{\\partial L}{\\partial w} = \\frac{1}{n}\\sum_{i} (p_i - y_i)\\,x_i " + teq(g[0]), "\\frac{\\partial L}{\\partial b} = \\frac{1}{n}\\sum_{i} (p_i - y_i) " + teq(g[1])],
      html: tbl(["i", "p − y", "(p − y)·x"], xs.map(function (x, i) { return [i + 1, span(p[i] - ys[i]), span((p[i] - ys[i]) * x)]; }), ["mean", f(g[1]), f(g[0])]),
      show: { curve: "guess", err: true } });
    st.push({ phase: "g", title: "Training: the first step from zero",
      text: "Start from $w = 0$, $b = 0$: every probability is 0.5 and the loss is $\\log 2 \\approx " + f(Math.LN2) + "$. The gradient points the way; one step with $\\eta = 0.5$ moves to $w " + teq(R0[1].w) + "$, $b " + teq(R0[1].b) + "$ and the loss " + (R0[1].L < R0[0].L - 1e-9 ? "drops to about " + f(R0[1].L) + "." : R0[1].L > R0[0].L + 1e-9 ? "rises to about " + f(R0[1].L) + ": for these data the step is too long." : "stays the same, because the gradient is zero."),
      tex: ["\\begin{aligned} \\tfrac{\\partial L}{\\partial w} &= \\tfrac{1}{n}\\textstyle\\sum_i (0.5 - y_i)\\,x_i " + teq(R0[0].gw) + " \\\\ \\tfrac{\\partial L}{\\partial b} &= \\tfrac{1}{n}\\textstyle\\sum_i (0.5 - y_i) " + teq(R0[0].gb) + " \\end{aligned}",
        "\\begin{aligned} w &\\leftarrow 0 - 0.5 \\times " + fp(R0[0].gw) + " " + teq(R0[1].w) + " \\\\ b &\\leftarrow 0 - 0.5 \\times " + fp(R0[0].gb) + " " + teq(R0[1].b) + " \\end{aligned}"],
      show: { curve: "train1", path: 1 } });
    st.push({ phase: "g", title: "Train until the gradient vanishes",
      text: (Rc.status === "converged" ? "After <b>" + lastc.t + (lastc.t === 1 ? " step" : " steps") + "</b> the gradient is shorter than " + TOL + "." : jumps(Rc.path) ? "The learning rate 0.5 is too large for these data: the weights jump back and forth and never settle. We stop after " + lastc.t.toLocaleString("en") + " steps." : Rc.status === "max" ? "We stop at the limit of " + lastc.t.toLocaleString("en") + " steps, although the gradient is not yet shorter than " + TOL + "." : "The training diverges after " + lastc.t + " steps.") +
        " There is no formula for this answer — unlike 03-01, setting the gradient to zero gives equations with $\\sigma$ inside that cannot be solved for w and b. " +
        (F.sep ? "<b>These data are separable</b>: one boundary leaves nobody on the wrong side. A steeper curve then always lowers the loss, so the weights grow without end. See steps 18 and 19." :
          "The best fit (green) is $w " + teq(F.w, 3) + "$, $b " + teq(F.b, 3) + "$ with $L " + teq(F.L) + "$" + (lam > 0 ? " (cross-entropy plus the penalty with $\\lambda = " + lam + "$)" : "") + "" + (Math.abs(F.w) < 1e-9 ? "; the curve is flat and has no boundary" : "; the boundary is at " + minus(f(F.x0, 3)) + " h") + ". The loss is convex, so there is only one minimum and gradient descent cannot get stuck elsewhere."),
      tex: F.sep ? [] : ["(w, b) \\approx (" + f(lastc.w, 3) + ",\\ " + f(lastc.b, 3) + ")", "L " + teq(lastc.L)],
      after: F.sep ? "" : "These are the values at the last step of the training.",
      ctl: { again: "▶ Watch the training" },
      show: function () { return { trainAnim: Rc.path, anim: 6000, bnd: true, col: COL.fit, path: "conv", side: { type: "lossT", path: Rc.path } }; } });
    st.push({ phase: "g", title: "One bowl, one bottom",
      text: "The picture shows the loss of every pair $(w, b)$: dark is good. " + walkText() + " The curvature of the cross-entropy is never negative in any direction, so the loss is <b>convex</b> and has no second valley to get stuck in. The long narrow shape explains the many steps. Centring the hours makes it rounder (03-02).",
      tex: ["H = \\frac1n\\sum_i p_i(1 - p_i)\\begin{pmatrix} x_i^2 & x_i \\\\ x_i & 1 \\end{pmatrix} \\succeq 0"],
      after: "$H$ is the matrix of the second derivatives. The sign $\\succeq 0$ means: no negative curvature in any direction.",
      ctl: { again: "▶ Start the four walks" },
      show: function () { return { hidePlane: true, anim: 6000, side: { type: "bowl" } }; } });
    st.push({ phase: "g", title: "Two inputs: the boundary is a line",
      text: "Twelve new students with two inputs: hours revised and hours slept. The score becomes $z = w_1x_1 + w_2x_2 + b$, and nothing else changes: the same loss, the same $p - y$. Where the score is zero, we get a straight line. The weights form an arrow at right angles to this line, pointing to the “pass” side. The thin lines join points of equal probability.",
      tex: ["\\nabla_{\\mathbf w} L = \\frac1n\\sum_i (p_i - y_i)\\,\\mathbf x_i"],
      after: "The inputs are centred before training. Learning rate 0.3, 400 steps from zero.",
      ctl: { again: "▶ Train again" },
      show: function () { return { hidePlane: true, anim: 6000, side: { type: "two" } }; } });
    var zb = -5, pb = sig(zb);
    st.push({ phase: "b", title: "Why not squared error?",
      text: "Squared error $(p - y)^2$ looks natural, but its gradient contains $\\sigma'(z) = p(1 - p)$ without anything to cancel it. When the model is confidently wrong ($z = " + zb + "$ for a student who passed, $p \\approx " + f(pb) + "$), the curve is flat and the gradient almost vanishes: learning stalls exactly where it is needed most. Cross-entropy keeps the slope $p - y$ near −1. Squared error on probabilities is also not convex in $w$ and $b$.",
      tex: ["\\begin{aligned} \\tfrac{\\partial}{\\partial z}(p - y)^2 &= 2(p - y)\\,p(1 - p) \\\\ &\\approx " + f(2 * (pb - 1) * pb * (1 - pb)) + " \\end{aligned}", "\\text{cross-entropy: } \\frac{\\partial \\ell}{\\partial z} = p - y \\approx " + f(pb - 1)],
      html: lossCurvesSvg(),
      show: { curve: "fit" } });
    var SEP = PRESETS.separable.make();
    st.push({ phase: "b", title: "Separable data: weights without end",
      text: "Now six students of whom everyone above 3.5 hours passed and everyone below failed. One boundary separates them perfectly. Now a steeper curve always fits better, so the maximum-likelihood weight is infinite. Training never arrives: the loss keeps falling and $w$ keeps growing, slower and slower.",
      tex: ["L(c\\,w,\\ c\\,b) \\to 0 \\quad \\text{for } c \\to \\infty"],
      after: "$c$ is a factor that makes the weight and the bias larger. The boundary stays where it is.",
      ctl: { again: "▶ Train for 20,000 steps" },
      show: function () { var R = run(SEP, 0, 0.5, 0, 0, 20000).path; return { data: SEP, trainAnim: R, anim: 6000, bnd: true, col: COL.hand, side: { type: "wT", path: R } }; } });
    st.push({ phase: "b", title: "A prior keeps the weights finite (MAP)",
      text: "A <b>prior</b> belief that weights are small repairs this. Maximising likelihood × prior (<b>MAP</b>) with a Gaussian prior on $w$ adds the L2 penalty of 03-05 to the loss. Now a steeper curve costs something, and the weight settles. The boundary stays at 3.5 hours; only the certainty changes. scikit-learn's <code>LogisticRegression</code> uses such a penalty unless you switch it off.",
      tex: ["\\min_{w, b}\\ L(w, b) + \\frac{\\lambda}{2} w^2", "\\frac{\\partial}{\\partial w}:\\ \\frac1n\\sum_i (p_i - y_i)\\,x_i + \\lambda w"],
      after: "The prior is $P(w) \\propto e^{-\\lambda n w^2/2}$. The sign $\\propto$ means “proportional to”.",
      ctl: { label: "λ", vals: [0.001, 0.01, 0.1, 1].map(function (a) { return [a, String(a)]; }), def: 0.01 },
      show: function (l) { var q = fit(SEP, l); return { data: SEP, params: { w: q.w, b: q.b }, bnd: true, col: COL.fit, side: { type: "lamP", d: SEP, lam: l } }; },
      read: function (l) { var q = fit(SEP, l); return "λ = " + l + ": w ≈ <b>" + f(q.w, 3) + "</b>, b ≈ " + f(q.b, 3) + "; a student with 4 hours gets p ≈ " + f(sig(4 * q.w + q.b), 3); } });
    st.push({ phase: "b", title: "Does 80% mean 80%?",
      text: "A probability can be checked. Collect all students to whom the model gave about 80% and count how many passed. If it is about 80%, and the same holds for the other groups, the model is <b>calibrated</b>: the dots lie on the diagonal. Here are 4,000 simulated students. Multiply the scores by a factor: every yes/no decision stays the same, but the probabilities become too bold or too timid.",
      tex: ["p = \\sigma(k\\,z)"],
      after: "$z$ is the score, $k$ is the factor, and $\\sigma$ is the sigmoid.",
      ctl: { label: "scores ×", vals: [[1, "1"], [3, "3 (too bold)"], [0.33, "0.33 (too timid)"]], def: 1 },
      show: function (k) { return { hidePlane: true, side: { type: "cal", c: calib(k) } }; },
      read: function (k) { var c = calib(k); return "accuracy " + f(100 * c.acc, 1) + "%, cross-entropy <b>" + f(c.L, 3) + "</b>"; } });
    return st;
  }

  // the first step from zero; if the gradient there is already zero, the step stays where it is
  function firstStep() { var r = run(data, lam, 0.5, 0, 0, 1).path; return r.length > 1 ? r : [r[0], r[0]]; }
  // true if the loss still goes up now and then at the end of a long run: the learning rate is too large
  function jumps(P) { for (var k = Math.max(1000, P.length - 50); k < P.length; k++) if (P[k].L > P[k - 1].L + 1e-7) return true; return false; }
  var walkRuns = null, walkKey = "";
  function getWalks() { var k = JSON.stringify([data, lam]); if (walkKey !== k) { walkRuns = walks(data, lam); walkKey = k; } return walkRuns; }
  function inMap(w, b) { return w >= MR_.w0 && w <= MR_.w1 && b >= MR_.b0 && b <= MR_.b1; }
  function walkText() {
    if (F.sep) return "Four walks start at different points and all follow the same valley. These data are separable, so the valley has no lowest point, and the walks never arrive.";
    if (!inMap(F.w, F.b)) return "Four walks start at different points and all follow the same valley. The lowest point lies outside the picture, at $w \\approx " + f(F.w, 2) + "$, $b \\approx " + f(F.b, 2) + "$.";
    return "Four walks start at different points and all " + (getWalks().every(function (r) { return r.status === "converged"; }) ? "end at the same star." : "move towards the same star; the last part of the way is very flat, and not all of them arrive within " + MAXSTEPS.toLocaleString("en") + " steps.") + " That is no accident.";
  }

  /* ---------- drawing ---------- */
  function curvePath(w, b) {
    var d = ""; for (var k = 0; k <= 160; k++) { var x = view.x0 + k / 160 * (view.x1 - view.x0); d += (k ? "L" : "M") + X(x).toFixed(1) + "," + Y(sig(w * x + b)).toFixed(1); } return d;
  }
  function trainFrame(P) { var k = Math.round(Math.exp(rev * Math.log(P.length)) - 1); return P[Math.max(0, Math.min(P.length - 1, k))]; }
  function curveParams() {
    if (show.trainAnim) return trainFrame(show.trainAnim);
    if (show.params) return show.sweep ? { w: rev * show.params.w, b: rev * show.params.b } : show.params;
    if (show.curve === "guess") return GUESS;
    if (show.curve === "train1") { var r = firstStep(); return { w: r[1].w, b: r[1].b }; }
    if (show.curve === "fit" && F && !F.sep) return { w: F.w, b: F.b };
    if (show.curve === "fit" && F && F.sep) { var rr = run(data, lam, 0.5, 0, 0, 3000).path; var q = rr[rr.length - 1]; return { w: q.w, b: q.b }; }
    return null;
  }
  function drawPlot() {
    drawSide(); if (show.hidePlane) { drawLegend(); return; }
    var pts = show.data || data;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var defs = el("defs", {}), cp = el("clipPath", { id: "lg-clip" }, defs); el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB }, cp);
    for (var t = Math.ceil(view.x0); t <= view.x1; t++) { el("line", { x1: X(t), x2: X(t), y1: MT, y2: PH - MB, stroke: COL.grid }); txt(X(t), PH - MB + 15, t, { "text-anchor": "middle", "font-size": 11, fill: COL.muted }); }
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) { el("line", { x1: ML, x2: PW - MR, y1: Y(v), y2: Y(v), stroke: v === 0.5 ? "#cbd2d9" : COL.grid, "stroke-dasharray": v === 0.5 ? "4 3" : "" }); txt(ML - 6, Y(v) + 4, v, { "text-anchor": "end", "font-size": 11, fill: COL.muted }); });
    el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB, fill: "none", stroke: "#9aa5b1" });
    txt((ML + PW - MR) / 2, PH - 8, "hours revised x", { "text-anchor": "middle", "font-size": 12, fill: COL.ink });
    txt(14, (MT + PH - MB) / 2, "passed (1) / failed (0), probability p", { "text-anchor": "middle", "font-size": 12, fill: COL.ink, transform: "rotate(-90 14 " + (MT + PH - MB) / 2 + ")" });
    var g = el("g", { "clip-path": "url(#lg-clip)" });
    if (show.lin) el("line", { x1: X(view.x0), y1: Y(show.lin.w * view.x0 + show.lin.b), x2: X(view.x1), y2: Y(show.lin.w * view.x1 + show.lin.b), stroke: COL.lin, "stroke-width": 2.2, "stroke-dasharray": "6 4" }, g);
    var cpm = curveParams();
    if (F && !F.sep && show.curve && show.curve !== "fit") el("path", { d: curvePath(F.w, F.b), fill: "none", stroke: COL.fit, "stroke-width": 1.4, "stroke-dasharray": "4 3", opacity: 0.8 }, g);
    if (cpm) {
      var col = show.col || (show.curve === "fit" ? COL.fit : COL.hand);
      if (show.bnd && Math.abs(cpm.w) > 1e-9) { var xb = -cpm.b / cpm.w; el("line", { x1: X(xb), x2: X(xb), y1: MT, y2: PH - MB, stroke: col, "stroke-width": 1.6, "stroke-dasharray": "3 3" }, g); txt(X(xb) + 6, Y(0.24), "boundary x = " + minus(f(xb, 2)), { "font-size": 12, fill: col, "font-weight": 700, class: "lg-lab" }, g); }
      el("path", { d: curvePath(cpm.w, cpm.b), fill: "none", stroke: col, "stroke-width": 3 }, g);
      if (show.trainAnim) txt(PW - MR - 8, Y(0.09), "step " + cpm.t + ":  w = " + minus(cpm.w.toFixed(3)) + ",  b = " + minus(cpm.b.toFixed(3)), { "text-anchor": "end", "font-size": 13, "font-weight": 700, fill: COL.ink, class: "lg-lab" }, g);
      if (show.mark != null) { var pm = sig(cpm.w * show.mark + cpm.b); el("path", { d: "M" + X(show.mark) + "," + Y(0) + "V" + Y(pm) + "H" + X(view.x0), fill: "none", stroke: COL.ink, "stroke-dasharray": "3 3" }, g); el("circle", { cx: X(show.mark), cy: Y(pm), r: 5, fill: COL.ink }, g); }
      pts.forEach(function (p) {
        var q = sig(cpm.w * p[0] + cpm.b);
        if (show.lik) el("line", { x1: X(p[0]), x2: X(p[0]), y1: Y(p[1] ? 0 : 1), y2: Y(p[1] ? q : q), stroke: COL.bar, "stroke-width": 7, opacity: 0.55 }, g);
        if (show.err) el("line", { x1: X(p[0]), x2: X(p[0]), y1: Y(p[1]), y2: Y(q), stroke: q - p[1] > 0 ? COL.fail : COL.pass, "stroke-width": 2.4 }, g);
      });
      if (show.tan != null && data[show.tan]) {
        var xt = data[show.tan][0], zt = cpm.w * xt + cpm.b, pt = sig(zt), slope = pt * (1 - pt) * cpm.w, hw = 1.1;
        el("line", { x1: X(xt - hw), y1: Y(pt - hw * slope), x2: X(xt + hw), y2: Y(pt + hw * slope), stroke: "#7c3aed", "stroke-width": 2, "stroke-dasharray": "6 4" }, g);
        el("circle", { cx: X(xt), cy: Y(pt), r: 5, fill: "#7c3aed" }, g);
      }
    }
    pts.forEach(function (p, i) {
      el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 7, fill: p[1] ? COL.pass : "#fff", stroke: p[1] ? COL.pass : COL.fail, "stroke-width": 2.4 }, g);
      if (pts.length <= 10) txt(X(p[0]), Y(p[1]) + (p[1] ? -12 : 20), i + 1, { "text-anchor": "middle", "font-size": 11, fill: COL.muted }, g);
    });
    drawLegend();
  }
  /* ---------- the second plot ---------- */
  var side = app.querySelector("#lg-side"), SW = 420, SH = 250;
  function ax(x0, x1, y0, y1, xl, yl, xt, yt, lx) {
    var A = { l: 50, r: SW - 12, t: 14, b: SH - 40 };
    function m(v) { return lx ? Math.log10(v) : v; }
    A.X = function (v) { return A.l + (m(v) - m(x0)) / (m(x1) - m(x0)) * (A.r - A.l); }; A.Y = function (v) { return A.b - (v - y0) / (y1 - y0) * (A.b - A.t); };
    xt.forEach(function (v) { el("line", { x1: A.X(v), x2: A.X(v), y1: A.t, y2: A.b, stroke: COL.grid }, side); txt(A.X(v), A.b + 14, v >= 1000 ? v.toLocaleString("en") : minus(v), { "text-anchor": "middle", "font-size": 10.5, fill: COL.muted }, side); });
    yt.forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: COL.grid }, side); txt(A.l - 5, A.Y(v) + 4, minus(v), { "text-anchor": "end", "font-size": 10.5, fill: COL.muted }, side); });
    el("rect", { x: A.l, y: A.t, width: A.r - A.l, height: A.b - A.t, fill: "none", stroke: "#9aa5b1" }, side);
    txt((A.l + A.r) / 2, SH - 8, xl, { "text-anchor": "middle", "font-size": 11.5, fill: COL.ink }, side); var ym = (A.t + A.b) / 2; txt(13, ym, yl, { "text-anchor": "middle", "font-size": 11.5, fill: COL.ink, transform: "rotate(-90 13 " + ym + ")" }, side);
    return A;
  }
  function lossAx(P, ti) {   // the vertical range follows the data: 0.4 to 0.7 for the six students, from 0 when the loss gets smaller
    var a = Infinity, b = 0; P.forEach(function (q) { a = Math.min(a, q.L); b = Math.max(b, q.L); });
    var y0 = a < 0.4 ? 0 : 0.4, y1 = b > 0.7 ? Math.ceil(b) : 0.7, tk = b > 0.7 ? seq(0, y1, 4) : y0 ? [0.4, 0.5, 0.6, 0.7] : [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
    if (b > 0.7) y0 = 0;
    return ax(1, Math.max(P.length, 10), y0, y1, "training step (log scale)", lam > 0 ? "cross-entropy + penalty" : "cross-entropy", ti, tk, true);
  }
  function ln(A, P, col, o) { el("path", Object.assign({ d: P.map(function (q, k) { return (k ? "L" : "M") + A.X(q[0]).toFixed(1) + "," + Math.max(A.t - 40, Math.min(A.b + 40, A.Y(q[1]))).toFixed(1); }).join(""), fill: "none", stroke: col, "stroke-width": 2.4 }, o || {}), side); }
  function seq(a, b, n) { var o = []; for (var k = 0; k <= n; k++) o.push(a + (b - a) * k / n); return o; }
  function pt(A, x, y, col, r) { el("circle", { cx: A.X(x), cy: A.Y(y), r: r || 5, fill: col, stroke: "#fff", "stroke-width": 1.5 }, side); }
  var bowlURL = null, bowlKey = "", twoRun = null;
  function drawSide() {
    while (side.firstChild) side.removeChild(side.firstChild);
    var s = show.side, A; side.style.display = s ? "" : "none"; if (!s) return;
    SH = s.type === "two" ? 412 : 250; side.setAttribute("viewBox", "0 0 420 " + SH);   // equal scales, so that the right angle looks like one
    if (s.type === "odds") {
      A = ax(0, 7, -4, 4, "hours revised x", "score z = log-odds", [0, 1, 2, 3, 4, 5, 6, 7], [-4, -2, 0, 2, 4]);
      ln(A, [[0, -3.5], [7, 3.5]], COL.hand); ln(A, [[0, 0], [7, 0]], COL.muted, { "stroke-width": 1, "stroke-dasharray": "3 3" }); pt(A, s.x, s.x - 3.5, COL.ink);
      txt(A.X(0.2), A.Y(3.2), "one hour more: score + 1, odds × 2.718", { "font-size": 11.5, "font-weight": 700, fill: COL.ink }, side);
    } else if (s.type === "cost") {
      A = ax(0, 1, 0, 5, "probability P given to what happened", "cost", [0, 0.25, 0.5, 0.75, 1], [0, 1, 2, 3, 4, 5]);
      ln(A, seq(0.005, 1, 200).map(function (q) { return [q, -Math.log(q)]; }).filter(function (q) { return q[1] <= 5; }), COL.pass); ln(A, [[0, 1], [0.5, 1], [0.5, 0], [1, 0]], COL.hand, { "stroke-dasharray": "6 4" });
      el("line", { x1: A.X(s.p), x2: A.X(s.p), y1: A.b, y2: A.Y(-Math.log(s.p)), stroke: COL.ink, "stroke-dasharray": "3 3" }, side); pt(A, s.p, -Math.log(s.p), COL.ink);
      txt(A.X(0.2), A.Y(2.6), "cross-entropy −log P", { "font-size": 11.5, "font-weight": 700, fill: COL.pass }, side); txt(A.X(0.53), A.Y(0.95), "right or wrong (0 or 1)", { "font-size": 11.5, "font-weight": 700, fill: COL.hand, class: "lg-lab" }, side);
    } else if (s.type === "chain") {
      var bx = [["x", f(s.x)], ["z = wx + b", f(s.z)], ["p = σ(z)", f(s.p, 3)], ["loss ℓ", f(s.y ? -Math.log(s.p) : -Math.log(1 - s.p), 3)]], fw = Math.min(4, Math.floor(rev * 8) + 1), bk = rev >= 1 ? 3 : Math.max(0, Math.floor(rev * 8) - 3), xs0 = [8, 104, 214, 324], wd = [66, 82, 82, 88];
      var d1 = s.y ? -1 / s.p : 1 / (1 - s.p), d2 = s.p * (1 - s.p), acc = [["∂ℓ/∂p", d1, "", 3], ["∂ℓ/∂z", s.p - s.y, "× " + f(d2, 3), 2], ["∂ℓ/∂w", (s.p - s.y) * s.x, "× x = " + f(s.x), 1]];
      txt(SW / 2, 20, "student " + s.k + ", y = " + s.y + ", first guess", { "text-anchor": "middle", "font-size": 12.5, "font-weight": 700, fill: COL.ink }, side);
      bx.forEach(function (b, k) { var on = k < fw; el("rect", { x: xs0[k], y: 50, width: wd[k], height: 52, rx: 6, fill: on ? "#eff6ff" : "#fff", stroke: on ? COL.pass : "#cbd2d9", "stroke-width": 1.5 }, side); txt(xs0[k] + wd[k] / 2, 70, b[0], { "text-anchor": "middle", "font-size": 12, fill: COL.ink }, side); if (on) txt(xs0[k] + wd[k] / 2, 91, minus(b[1]), { "text-anchor": "middle", "font-size": 14, "font-weight": 700, fill: COL.pass }, side); if (k) txt((xs0[k - 1] + wd[k - 1] + xs0[k]) / 2, 81, "→", { "text-anchor": "middle", "font-size": 16, fill: on ? COL.pass : "#cbd2d9" }, side); });
      acc.forEach(function (a, k) { if (k >= bk) return; var c = xs0[a[3]] + wd[a[3]] / 2 - (k ? 0 : 0); if (a[2]) txt(xs0[a[3] + 1] - 6, 140, a[2], { "text-anchor": "middle", "font-size": 11, fill: COL.muted }, side); txt(c, 172, a[0], { "text-anchor": "middle", "font-size": 12.5, fill: COL.ink }, side); txt(c, 194, minus(f(a[1], 3)), { "text-anchor": "middle", "font-size": 15, "font-weight": 700, fill: COL.fail }, side); if (k) txt(xs0[a[3] + 1] - 6, 184, "←", { "text-anchor": "middle", "font-size": 16, fill: COL.fail }, side); });
      txt(SW / 2, 230, "blue: forward, from the input to the loss.  red: backward, link by link", { "text-anchor": "middle", "font-size": 11, fill: COL.muted }, side);
    } else if (s.type === "lossT" || s.type === "wT") {
      var P = s.path, T = P.length, now = trainFrame(P), hi = s.type === "wT" ? Math.ceil(P[T - 1].w) : 0.7, key = s.type === "wT" ? "w" : "L";
      var ti = [1, 10, 100, 1000, 10000].filter(function (v) { return v <= Math.max(T, 10); });
      A = s.type === "wT" ? ax(1, Math.max(T, 10), 0, hi, "training step (log scale)", "weight w", ti, seq(0, hi, hi > 8 ? hi / 2 : hi), true) : lossAx(P, ti);
      var Q = []; for (var k = 0; k <= 160; k++) { var q = P[Math.round(Math.exp(k / 160 * Math.log(T)) - 1)]; if (q.t <= now.t) Q.push([q.t + 1, q[key]]); }
      ln(A, Q, s.type === "wT" ? COL.hand : COL.fit); pt(A, now.t + 1, now[key], COL.ink); txt(A.r - 6, A.t + 16, "loss " + now.L.toFixed(4), { "text-anchor": "end", "font-size": 12, "font-weight": 700, fill: COL.ink, class: "lg-lab" }, side);
    } else if (s.type === "bowl") {
      A = ax(MR_.w0, MR_.w1, MR_.b0, MR_.b1, "weight w", "bias b", [-1, 0, 1, 2, 3, 4], [-12, -9, -6, -3, 0, 3]);
      var ky = JSON.stringify([data, lam]); if (bowlKey !== ky) { var cv = document.createElement("canvas"); cv.width = 180; cv.height = 100; var c2 = cv.getContext("2d"); c2.putImageData(mapImage(c2, 180, 100, lam), 0, 0); bowlURL = cv.toDataURL(); bowlKey = ky; }
      el("image", { href: bowlURL, x: A.l, y: A.t, width: A.r - A.l, height: A.b - A.t, preserveAspectRatio: "none" }, side);
      var cg = el("clipPath", { id: "lg-bc" }, side); el("rect", { x: A.l, y: A.t, width: A.r - A.l, height: A.b - A.t }, cg);
      CORNERS.forEach(function (a, wi) { var R = getWalks()[wi].path, m = Math.round(Math.exp(rev * Math.log(R.length)) - 1), D = "", st = Math.max(1, Math.floor(m / 400)); for (var k = 0; k <= m; k += k < 60 ? 1 : st) D += (D ? "L" : "M") + A.X(R[k].w).toFixed(1) + "," + A.Y(R[k].b).toFixed(1); el("path", { d: D, fill: "none", stroke: COL.hand, "stroke-width": 2.4, "clip-path": "url(#lg-bc)" }, side); el("circle", { cx: A.X(a[0]), cy: A.Y(a[1]), r: 4, fill: "#fff", stroke: COL.hand, "stroke-width": 2 }, side); if (inMap(R[m].w, R[m].b)) el("circle", { cx: A.X(R[m].w), cy: A.Y(R[m].b), r: 5, fill: COL.hand, stroke: "#fff" }, side); });
      if (F && !F.sep && inMap(F.w, F.b)) txt(A.X(F.w), A.Y(F.b) + 7, "★", { "text-anchor": "middle", "font-size": 20, fill: COL.fit, stroke: "#fff", "stroke-width": 0.6 }, side);
    } else if (s.type === "two") {
      if (!twoRun) twoRun = run2(TWO, 0.3, 400);
      A = ax(0, 7, 3, 10, "hours revised x₁", "hours slept x₂", [0, 1, 2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8, 9, 10]);
      var m2 = Math.round(Math.exp(rev * Math.log(401)) - 1), W = twoRun.path[m2], nn = Math.hypot(W[0], W[1]), cc = el("clipPath", { id: "lg-tc" }, side), gg = el("g", { "clip-path": "url(#lg-tc)" }, side); el("rect", { x: A.l, y: A.t, width: A.r - A.l, height: A.b - A.t }, cc);
      if (nn > 1e-6) [[0.1, 1], [0.25, 1], [0.5, 3], [0.75, 1], [0.9, 1]].forEach(function (c) { var h = Math.log(c[0] / (1 - c[0])) - W[2], ux = W[0] / nn, uy = W[1] / nn, x0 = twoRun.m[0] + ux * h / nn, y0 = twoRun.m[1] + uy * h / nn; el("line", { x1: A.X(x0 - 20 * uy), y1: A.Y(y0 + 20 * ux), x2: A.X(x0 + 20 * uy), y2: A.Y(y0 - 20 * ux), stroke: c[0] === 0.5 ? COL.fit : "#94a3b8", "stroke-width": c[1], "stroke-dasharray": c[0] === 0.5 ? "" : "4 3" }, gg); if (c[0] === 0.5) { el("line", { x1: A.X(x0), y1: A.Y(y0), x2: A.X(x0 + W[0]), y2: A.Y(y0 + W[1]), stroke: COL.ink, "stroke-width": 2.6 }, gg); el("circle", { cx: A.X(x0 + W[0]), cy: A.Y(y0 + W[1]), r: 4, fill: COL.ink }, gg); } });
      TWO.forEach(function (p) { el("circle", { cx: A.X(p[0]), cy: A.Y(p[1]), r: 5.5, fill: p[2] ? COL.pass : "#fff", stroke: p[2] ? COL.pass : COL.fail, "stroke-width": 2 }, side); });
      txt(A.r - 6, A.b - 8, "step " + m2 + ": w = (" + minus(W[0].toFixed(2)) + ", " + minus(W[1].toFixed(2)) + "), loss " + loss2(TWO, twoRun, W).toFixed(3), { "text-anchor": "end", "font-size": 12, "font-weight": 700, fill: COL.ink, class: "lg-lab" }, side);
    } else if (s.type === "lamP") {
      A = ax(0.001, 1, 0, 7, "prior strength λ (log scale)", "best weight w", [0.001, 0.01, 0.1, 1], [0, 1, 2, 3, 4, 5, 6, 7], true);
      ln(A, seq(-3, 0, 40).map(function (e) { var l = Math.pow(10, e); return [l, fit(s.d, l).w]; }), COL.fit); pt(A, s.lam, fit(s.d, s.lam).w, COL.ink);
    } else if (s.type === "cal") {
      A = ax(0, 1, 0, 1, "probability predicted by the model", "share that really passed", [0, 0.2, 0.4, 0.6, 0.8, 1], [0, 0.2, 0.4, 0.6, 0.8, 1]);
      ln(A, [[0, 0], [1, 1]], COL.muted, { "stroke-width": 1.4, "stroke-dasharray": "4 3" }); var B = s.c.bins.filter(function (b) { return b; }); ln(A, B, COL.pass, { "stroke-width": 1.4 }); B.forEach(function (b) { pt(A, b[0], b[1], COL.pass, 3 + Math.sqrt(b[2]) / 7); });
      txt(A.l + 8, A.t + 16, "size of a dot: number of students", { "font-size": 11, fill: COL.muted }, side);
    }
  }
  function drawLegend() {
    var lg = app.querySelector("#lg-legend"), h = '<span><i class="sq" style="background:' + COL.pass + '"></i>passed</span><span><i class="sq" style="background:#fff;border:2px solid ' + COL.fail + '"></i>failed</span>';
    if (show.hidePlane) { lg.innerHTML = ""; return; }
    if (show.trainAnim || show.params) h += '<span><i style="background:' + (show.col || COL.hand) + '"></i>' + (show.trainAnim ? "curve during training" : "curve") + "</span>";
    if (show.curve === "fit") h += '<span><i style="background:' + COL.fit + '"></i>' + (F && F.sep ? "after 3,000 training steps (there is no best fit)" : "best fit (maximum likelihood" + (lam > 0 ? ", with prior" : "") + ")") + "</span>";
    else if (show.curve) h += '<span><i style="background:' + COL.hand + '"></i>' + (show.curve === "train1" ? "after one step" : "first guess") + "</span>" + (F && F.sep ? "" : '<span><i style="background:' + COL.fit + '"></i>best fit</span>');
    if (show.lin) h += '<span><i style="background:' + COL.lin + '"></i>straight line on 0/1</span>';
    if (show.lik) h += '<span><i style="background:' + COL.bar + ';height:7px;opacity:.6"></i>probability given to what happened</span>';
    if (show.err) h += '<span><i style="background:' + COL.fail + '"></i>p − y > 0</span><span><i style="background:' + COL.pass + '"></i>p − y < 0</span>';
    lg.innerHTML = h;
  }

  /* ---------- the "Fit it yourself" panel ---------- */
  var map = app.querySelector("#lg-map"), MR_ = { w0: -1, w1: 4, b0: -12, b1: 3 };
  var sW = app.querySelector("#lg-w"), sB = app.querySelector("#lg-b"), sL = app.querySelector("#lg-lam"), sE = app.querySelector("#lg-eta");
  var ETA = 0.5, train = null;
  function lamFromSlider(v) { return v <= 0 ? 0 : parseFloat((0.001 * Math.pow(10, (v - 1) / 49.5)).toPrecision(2)); }   // 0, then 0.001 ... 0.1
  function sliderFromLam(l) { return l <= 0 ? 0 : Math.max(1, Math.round(1 + 49.5 * Math.log10(l / 0.001))); }
  function etaFromSlider(v) { return parseFloat((0.02 * Math.pow(10, v / 50)).toPrecision(2)); }        // 0.02 ... 2
  function sliderFromEta(e) { return Math.round(50 * Math.log10(e / 0.02)); }
  var mapImg = null;
  function mapImage(ctx, Wc, Hc, lm) {
    var img = ctx.createImageData(Wc, Hc), Ls = new Float64Array(Wc * Hc), Lmin = Infinity, Lmax = 0, i, j;
      for (j = 0; j < Hc; j++) for (i = 0; i < Wc; i++) {
        var w = MR_.w0 + (i + 0.5) / Wc * (MR_.w1 - MR_.w0), b = MR_.b1 - (j + 0.5) / Hc * (MR_.b1 - MR_.b0), L = data.length ? loss(data, w, b, lm) : 0;
        Ls[j * Wc + i] = L; if (L < Lmin) Lmin = L; if (L > Lmax) Lmax = L;
      }
      var sc = 0.02, den = Math.log(1 + (Math.min(Lmax, 8) - Lmin) / sc) || 1, levs = new Int16Array(Wc * Hc);
      for (i = 0; i < Wc * Hc; i++) levs[i] = Math.min(13, Math.floor(Math.log(1 + Math.max(0, Ls[i] - Lmin) / sc) / den * 14));
      for (j = 0; j < Hc; j++) for (i = 0; i < Wc; i++) {
        var k = j * Wc + i, L0 = levs[k], edge = (i + 1 < Wc && levs[k + 1] !== L0) || (j + 1 < Hc && levs[k + Wc] !== L0), t = L0 / 13;
        var r = Math.round(36 + 214 * t), gg = Math.round(84 + 166 * t), bl = Math.round(160 + 92 * t);
        if (edge) { r = Math.round(r * 0.78); gg = Math.round(gg * 0.78); bl = Math.round(bl * 0.82); }
        img.data[4 * k] = r; img.data[4 * k + 1] = gg; img.data[4 * k + 2] = bl; img.data[4 * k + 3] = 255;
      }
    return img;
  }
  function drawMap() {
    var ctx = map.getContext("2d"), Wc = map.width, Hc = map.height;
    if (!mapImg) mapImg = mapImage(ctx, Wc, Hc, lam);
    ctx.putImageData(mapImg, 0, 0);
    function bx(w) { return (w - MR_.w0) / (MR_.w1 - MR_.w0) * Wc; } function by(b) { return (MR_.b1 - b) / (MR_.b1 - MR_.b0) * Hc; }
    ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = 1;
    for (var w = Math.ceil(MR_.w0); w <= MR_.w1; w++) { ctx.beginPath(); ctx.moveTo(bx(w), 0); ctx.lineTo(bx(w), Hc); ctx.stroke(); }
    for (var b = Math.ceil(MR_.b0 / 3) * 3; b <= MR_.b1; b += 3) { ctx.beginPath(); ctx.moveTo(0, by(b)); ctx.lineTo(Wc, by(b)); ctx.stroke(); }
    if (train && train.path.length > 1) {
      ctx.strokeStyle = "#d97706"; ctx.lineWidth = 2; ctx.beginPath();
      train.path.forEach(function (q, i) { var px = Math.max(-50, Math.min(Wc + 50, bx(q.w))), py = Math.max(-50, Math.min(Hc + 50, by(q.b))); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
      ctx.stroke();
    }
    if (F && !F.sep && inMap(F.w, F.b)) { ctx.fillStyle = "#fff"; ctx.strokeStyle = "#16a34a"; ctx.lineWidth = 2; star(ctx, bx(F.w), by(F.b), 8); }
    ctx.fillStyle = "#d97706"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(bx(hand.w), by(hand.b), 6, 0, 7); ctx.fill(); ctx.stroke();
    app.querySelector("#lg-mapax").textContent = minus("Horizontal: weight w from " + MR_.w0 + " to " + MR_.w1 + ". Vertical: bias b from " + MR_.b0 + " to " + MR_.b1 + ".");
    app.querySelector("#lg-maphint").textContent = (lam > 0 ? "Loss (cross-entropy plus penalty)" : "Cross-entropy") + " of every curve (w, b): darker = smaller. " + (F && !F.sep ? (inMap(F.w, F.b) ? "★ best fit, " : minus("The best fit lies outside the map, at w ≈ " + f(F.w, 2) + ", b ≈ " + f(F.b, 2) + ". ")) : "") + "● your curve, orange: the gradient-descent path. " + (inMap(hand.w, hand.b) ? "" : "Your curve lies outside the map now. ") + "Tap to try that curve.";
  }
  function star(ctx, x, y, r) {
    ctx.beginPath();
    for (var k = 0; k < 10; k++) { var a = -Math.PI / 2 + k * Math.PI / 5, rr = k % 2 ? r * 0.45 : r; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }
  function drawBars() {
    var s = app.querySelector("#lg-bars"); while (s.firstChild) s.removeChild(s.firstChild);
    var W = 320, H = 130, ml = 8, mb = 18, n = data.length; if (!n) return;   // bars start 22 px below the top, under the title
    var costs = data.map(function (p) { var z = hand.w * p[0] + hand.b; return p[1] ? costOf(z) : costOf(-z); }), mx = Math.max(1, Math.max.apply(null, costs));
    var bw = Math.min(30, (W - 2 * ml) / n - 2);
    costs.forEach(function (c, i) {
      var x = ml + i * (W - 2 * ml) / n, h = Math.min(1, c / mx) * (H - mb - 28);
      el("rect", { x: x, y: H - mb - h, width: bw, height: h, fill: c > Math.LN2 ? COL.fail : COL.bar, opacity: 0.75 }, s);
      if (n <= 12) txt(x + bw / 2, H - 5, i + 1, { "text-anchor": "middle", "font-size": 10, fill: COL.muted }, s);
    });
    txt(ml, 9, "cost of each student, −log P(actual)", { "font-size": 10.5, fill: COL.ink }, s);
    txt(ml, 20, "red: worse than a coin flip (cost > log 2)", { "font-size": 10, fill: COL.fail }, s);
  }
  function drawHand() {
    sW.value = hand.w; sB.value = hand.b; app.querySelector("#lg-wv").textContent = minus(f(hand.w, 2)); app.querySelector("#lg-bv").textContent = minus(f(hand.b, 2));
    // move the thumbs only when they do not already stand for the value (two positions can round to the same number)
    if (lamFromSlider(+sL.value) !== lam) sL.value = sliderFromLam(lam);
    app.querySelector("#lg-lamv").textContent = f(lam, 4);
    if (etaFromSlider(+sE.value) !== ETA) sE.value = sliderFromEta(ETA);
    app.querySelector("#lg-etav").textContent = f(ETA, 3);
    var L = loss(data, hand.w, hand.b, lam), s = "Your curve: w = " + f(hand.w, 3) + ", b = " + f(hand.b, 3) + ", boundary " + (Math.abs(hand.w) > 1e-9 ? f(-hand.b / hand.w, 2) + " h" : "none") + (lam > 0 ? ", loss with penalty <b>" : ", loss <b>") + (L > 0 && L < 5e-5 ? "&lt; 0.0001" : f(L)) + "</b>";
    if (!data.length) s = "There are no students yet. Tap the small picture to add some.";
    else if (!F) s += " &nbsp;·&nbsp; no best fit: it needs a pass and a fail, with different hours";
    else if (!F.sep) s += " &nbsp;·&nbsp; best possible " + f(F.L);
    else if (F && F.sep) s += " &nbsp;·&nbsp; no finite best fit (separable data, λ = 0)";
    if (train && data.length) { var last = train.path[train.path.length - 1]; s += "<br>Gradient descent (η = " + f(ETA, 3) + "): " + (train.status === "converged" ? "stopped after " + last.t + (last.t === 1 ? " step" : " steps") : train.status === "diverged" ? "diverged after " + last.t + " steps" : jumps(train.path) ? last.t.toLocaleString("en") + (last.t === 1 ? " step" : " steps") + "; the weights jump back and forth, the learning rate is too large" : train.status === "max" ? "stopped at the limit of " + last.t.toLocaleString("en") + " steps; the gradient is not yet close to zero" : last.t + (last.t === 1 ? " step" : " steps") + " so far") + "."; }
    app.querySelector("#lg-score").innerHTML = minus(s);
    app.querySelector("#lg-best").disabled = !F || F.sep; app.querySelector("#lg-undo").disabled = !undo.length;
    ["#lg-conv", "#lg-step", "#lg-ten"].forEach(function (q) { app.querySelector(q).disabled = !data.length; });
    app.querySelectorAll(".st-ph").forEach(function (b) { b.disabled = !getSteps().some(function (t) { return t.phase === b.getAttribute("data-k"); }); });
    drawMap(); drawBars(); drawMini();
  }
  /* small copy of the data with your curve; tap to add a student */
  var mini = app.querySelector("#lg-mini");
  function mX(x) { return 26 + (x - view.x0) / (view.x1 - view.x0) * 286; } function mY(y) { return 160 - (y + 0.12) / 1.24 * 150; }
  function drawMini() {
    while (mini.firstChild) mini.removeChild(mini.firstChild);
    el("rect", { x: 26, y: 10, width: 286, height: 150, fill: "#fcfcfd", stroke: "#cbd2d9" }, mini); el("line", { x1: 26, x2: 312, y1: mY(0.5), y2: mY(0.5), stroke: "#cbd2d9", "stroke-dasharray": "4 3" }, mini);
    [0, 1].forEach(function (v) { txt(20, mY(v) + 4, v, { "text-anchor": "end", "font-size": 10, fill: COL.muted }, mini); }); for (var t = Math.ceil(view.x0); t <= view.x1; t++) txt(mX(t), 172, t, { "text-anchor": "middle", "font-size": 10, fill: COL.muted }, mini);
    txt(169, 186, "your data and your curve; tap to add a student", { "text-anchor": "middle", "font-size": 10.5, fill: COL.ink }, mini);
    var d = ""; for (var k = 0; k <= 120; k++) { var x = view.x0 + k / 120 * (view.x1 - view.x0); d += (k ? "L" : "M") + mX(x).toFixed(1) + "," + mY(sig(hand.w * x + hand.b)).toFixed(1); } el("path", { d: d, fill: "none", stroke: COL.hand, "stroke-width": 2.4 }, mini);
    data.forEach(function (p) { el("circle", { cx: mX(p[0]), cy: mY(p[1]), r: 5, fill: p[1] ? COL.pass : "#fff", stroke: p[1] ? COL.pass : COL.fail, "stroke-width": 2 }, mini); });
  }
  mini.addEventListener("pointerdown", function (ev) {
    if (!app.querySelector("#lg-add").checked) return;
    var r = mini.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * 320, py = (ev.clientY - r.top) / r.height * 190; if (px < 26 || px > 312 || py < 10 || py > 160) return;
    ev.preventDefault(); undo.push(JSON.stringify(data)); data.push([Math.round((view.x0 + (px - 26) / 286 * (view.x1 - view.x0)) * 10) / 10, py < mY(0.5) ? 1 : 0]); changedData();
  });
  function setHand(w, b) { hand.w = Math.round(w * 1000) / 1000; hand.b = Math.round(b * 1000) / 1000; drawHand(); }
  var startAt = [0, 0], ltm = null;
  function trainTo(n) {
    clearTimeout(ltm);
    if (!train) startAt = app.querySelector("#lg-start").value === "here" ? [hand.w, hand.b] : [0, 0];
    var cur = train ? train.path.length - 1 : 0, full = run(data, lam, ETA, startAt[0], startAt[1], n === "conv" ? "conv" : cur + n), N = full.path.length;
    function set(m) { train = { path: full.path.slice(0, m), status: m === N ? full.status : "running" }; var last = full.path[m - 1]; hand.w = last.w; hand.b = last.b; drawHand(); }
    if (n === 1 || N - cur < 3) { set(N); return; }
    var t0 = Date.now(); (function tick() { var u = Math.min(1, (Date.now() - t0) / 3000), m = u >= 1 ? N : Math.max(1, cur + Math.round(Math.exp(u * Math.log(N - cur)))); set(Math.min(N, m)); if (u < 1) ltm = setTimeout(tick, 40); })();
  }

  /* ---------- events ---------- */
  function changedData() { clearTimeout(ltm); setView(); mapImg = null; train = null; stepper.refresh(); drawHand(); }
  // a new setting ends a training that is still being drawn
  app.querySelector("#lg-play").addEventListener("input", function () { clearTimeout(ltm); }, true);
  sW.addEventListener("input", function () { train = null; setHand(parseFloat(sW.value), hand.b); });
  sB.addEventListener("input", function () { train = null; setHand(hand.w, parseFloat(sB.value)); });
  sL.addEventListener("input", function () { lam = lamFromSlider(parseFloat(sL.value)); mapImg = null; train = null; stepper.refresh(); drawHand(); });
  sE.addEventListener("input", function () { ETA = etaFromSlider(parseFloat(sE.value)); train = null; drawHand(); });
  map.addEventListener("pointerdown", function (ev) {
    ev.preventDefault(); clearTimeout(ltm); var r = map.getBoundingClientRect();
    train = null;
    setHand(MR_.w0 + (ev.clientX - r.left) / r.width * (MR_.w1 - MR_.w0), MR_.b1 - (ev.clientY - r.top) / r.height * (MR_.b1 - MR_.b0));
  });
  app.querySelector("#lg-step").addEventListener("click", function () { trainTo(1); });
  app.querySelector("#lg-ten").addEventListener("click", function () { trainTo(100); });
  app.querySelector("#lg-conv").addEventListener("click", function () { if (train && train.status !== "running") { hand.w = startAt[0]; hand.b = startAt[1]; } train = null; trainTo("conv"); });
  app.querySelector("#lg-start").addEventListener("change", function () { clearTimeout(ltm); train = null; drawHand(); });
  app.querySelector("#lg-best").addEventListener("click", function () { if (F && !F.sep) { clearTimeout(ltm); train = null; setHand(F.w, F.b); } });
  app.querySelector("#lg-guess").addEventListener("click", function () { clearTimeout(ltm); train = null; setHand(GUESS.w, GUESS.b); });
  sel.addEventListener("change", function () { loadPreset(sel.value); });
  app.querySelector("#lg-undo").addEventListener("click", function () { if (undo.length) { data = JSON.parse(undo.pop()); changedData(); } });
  app.querySelector("#lg-reset").addEventListener("click", function () { loadPreset(dataKey); });
  function loadPreset(k) { dataKey = k; sel.value = k; undo = []; data = PRESETS[k].make(); changedData(); }

  /* ---------- running a step ---------- */
  var rev = 1, tm = null, cur = null, pick = null, ctl = app.querySelector("#lg-ctl"), out = app.querySelector("#lg-out");
  function play() { clearTimeout(tm); var t0 = Date.now(), dur = show.anim; if (!dur) { rev = 1; drawPlot(); return; } (function tick() { rev = Math.min(1, (Date.now() - t0) / dur); drawPlot(); if (rev < 1) tm = setTimeout(tick, 40); })(); }
  function apply() {
    show = typeof cur.show === "function" ? cur.show(pick) : cur.show || {};
    svg.style.display = show.hidePlane ? "none" : "";
    var c = cur.ctl, h = "";
    if (c && c.vals) h += "<span>" + c.label + ":</span>" + c.vals.map(function (v, k) { return '<button type="button" data-k="' + k + '"' + (v[0] === pick ? ' class="on"' : "") + ">" + v[1] + "</button>"; }).join("");
    if (c && c.again) h += '<button type="button" data-k="again">' + c.again + "</button>";
    ctl.innerHTML = h; out.innerHTML = cur.read ? minus(cur.read(pick)) : "";
    play();
  }
  ctl.addEventListener("click", function (ev) { var b = ev.target.closest("button"); if (!b) return; stepper.stop(); if (b.getAttribute("data-k") !== "again") pick = cur.ctl.vals[+b.getAttribute("data-k")][0]; apply(); });

  setView(); setSize();
  var stepper = Stepper({
    bar: app.querySelector("#lg-bar"), card: card,
    phases: [{ key: "d", label: "1 · Score → probability" }, { key: "l", label: "2 · Likelihood" }, { key: "g", label: "3 · Gradient & training" }, { key: "b", label: "4 · Beyond" }],
    getSteps: getSteps,
    onStep: function (i, s) { cur = s; pick = s.ctl && s.ctl.vals ? s.ctl.def : null; apply(); },
    playMs: 7000, cardLabel: "Formula",
  });
  window.addEventListener("hashchange", function () {
    var h = U.readHash(), ch = false;
    if (h.data && PRESETS[h.data] && h.data !== dataKey) { dataKey = h.data; sel.value = dataKey; data = PRESETS[dataKey].make(); ch = true; }
    if (h.lam != null && isFinite(parseFloat(h.lam)) && parseFloat(h.lam) !== lam) { lam = Math.max(0, parseFloat(h.lam)); ch = true; }
    if (ch) changedData();
  });
  drawHand();
  window.LogfitApi = { run2: run2, loss2: loss2, calib: calib, TWO: TWO, sig: sig, loss: loss, grad: grad, fit: fit, run: run, walks: walks, getData: function () { return data; }, setData: function (d) { data = d; changedData(); }, steps: function () { return getSteps(); }, stepper: function () { return stepper; }, hand: hand, lam: function () { return lam; } };
}
