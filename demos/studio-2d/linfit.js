/* Linear regression and the normal equation, step by step: guess a line, measure it with squared residuals,
 * derive the least-squares line, check it with R², then get the same line from the normal equation XᵀXθ = Xᵀy
 * and see it as a projection (drawn to scale, see drawProj).
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * Every number is recomputed from the current points; demo-builds/check_linfit.py checks the
 * fit, MSE, R² and the step numbers against NumPy and scikit-learn.
 * URL hash presets: #step=N, #data=students|outlier|noisy|samex|empty, #w=..&b=.. (the hand-drawn line).
 */
/* What the signs of each step mean, by step title; stepper.js shows the line below the formulas. */
if (typeof window !== "undefined") window.StepperSymbols = {
  "A first guess": "$i$ is the number of the point, so $x_i$ and $y_i$ are the input and the output of point $i$.",
  "Square them and average: the mean squared error": "$n$ is the number of points, and $\\sum$ means “add up”.",
  "Set the slope in the b-direction to zero": "$\\partial$ marks a partial derivative: only one of the two parameters moves. $\\bar x$ and $\\bar y$ are the means, and $L$ is the MSE.",
  "Set the slope in the w-direction to zero": "$\\partial$ marks a partial derivative, $L$ is the MSE, and $\\bar x$ and $\\bar y$ are the means.",
  "The least-squares line": "$\\bar x$ and $\\bar y$ are the means of the inputs and the outputs.",
  "Check: the residuals of the best line": "$r_i$ is the residual of point $i$, and $L$ is the MSE.",
  "One loud point: outliers": "$R^2$ is the share of the variation that the line explains (step 11).",
  "Write all points at once: the matrix X": "$\\hat y$ is the list of all predictions, and $y$ the list of all outputs.",
  "How good is the fit? R²": "$S_{xy}$ and $S_{xx}$ are the sums of step 7. $S_{yy}$ is the sum of the $(y_i - \\bar y)^2$, the same number as $SST$. Here $r$ is the correlation, not a residual.",
  "Collect the sums: XᵀX and Xᵀy": "$^\\top$ swaps the rows and the columns of a matrix, and $n$ is the number of points.",
  "Solve the normal equation": "$\\det$ is the determinant of $X^\\top X$, $n$ the number of points and $S_{xx}$ the sum of step 7.",
  "The geometry: the best fit is a projection": "$\\lVert\\cdot\\rVert$ is the length of a list of numbers: the root of the sum of its squares.",
};
function LinfitDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  var STUDENTS = [[1, 3], [2, 5], [3, 4], [4, 7], [5, 8]];
  var PRESETS = {
    students: { label: "Five students (the running example)", xl: "hours revised", yl: "test score", unitX: "h", desc: "Each point is one student: $x$ = hours spent revising, $y$ = score in a short test (out of 10).",
      make: function () { return STUDENTS.map(function (p) { return p.slice(); }); } },
    outlier: { label: "Five students + one outlier", xl: "hours revised", yl: "test score", unitX: "h", desc: "The same five students and a sixth who revised 6 hours but was ill on the day and scored 2.",
      make: function () { return STUDENTS.concat([[6, 2]]).map(function (p) { return p.slice(); }); } },
    noisy: { label: "30 noisy points", xl: "x", yl: "y", unitX: "", desc: "30 points scattered around the line $y = 0.8x + 1.5$ with random noise.",
      make: function () { var r = lcg(7), d = []; for (var i = 0; i < 30; i++) { var x = 0.3 + 9.4 * r(); d.push([round(x, 2), round(0.8 * x + 1.5 + 1.1 * gauss(r), 2)]); } return d; } },
    samex: { label: "Everyone revised 3 hours (no solution)", xl: "hours revised", yl: "test score", unitX: "h", desc: "The same five scores, but every student revised exactly 3 hours.",
      make: function () { return STUDENTS.map(function (p) { return [3, p[1]]; }); } },
    empty: { label: "Empty: tap to add your own", xl: "x", yl: "y", unitX: "", desc: "Your own points.", make: function () { return []; } },
  };
  function round(v, k) { var m = Math.pow(10, k); return Math.round(v * m) / m; }

  var hash = U.readHash();
  var dataKey = PRESETS[hash.data] ? hash.data : "students";
  var data = PRESETS[dataKey].make();
  var GUESS0 = { w: 1, b: 2 };
  var hand = { w: isFinite(parseFloat(hash.w)) ? parseFloat(hash.w) : GUESS0.w, b: isFinite(parseFloat(hash.b)) ? parseFloat(hash.b) : GUESS0.b };
  var history = [];

  /* ---------- the maths ---------- */
  function sum(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s; }
  function fit(d) {
    var n = d.length; if (n < 2) return null;
    var xs = d.map(function (p) { return p[0]; }), ys = d.map(function (p) { return p[1]; });
    var xm = sum(xs) / n, ym = sum(ys) / n;
    var dx = xs.map(function (x) { return x - xm; }), dy = ys.map(function (y) { return y - ym; });
    var sxx = sum(dx.map(function (v) { return v * v; })), syy = sum(dy.map(function (v) { return v * v; }));
    var sxy = 0; for (var i = 0; i < n; i++) sxy += dx[i] * dy[i];
    if (sxx < 1e-12) return null;
    var w = sxy / sxx, b = ym - w * xm;
    var res = ys.map(function (y, i) { return y - (w * xs[i] + b); });
    var sse = sum(res.map(function (r) { return r * r; }));
    var ssr = sum(xs.map(function (x) { var e = w * x + b - ym; return e * e; }));
    return { n: n, xs: xs, ys: ys, xm: xm, ym: ym, dx: dx, dy: dy, sxx: sxx, syy: syy, sxy: sxy, w: w, b: b, res: res, sse: sse, mse: sse / n, sst: syy, ssr: ssr,
      r2: syy > 1e-12 ? 1 - sse / syy : NaN, r: syy > 1e-12 ? sxy / Math.sqrt(sxx * syy) : NaN,   // 0/0 when all y are equal
      sx: sum(xs), sy: sum(ys), sxx0: sum(xs.map(function (x) { return x * x; })), sxy0: sum(xs.map(function (x, i) { return x * ys[i]; })), syy0: sum(ys.map(function (y) { return y * y; })) };
  }
  function mse(d, w, b) { if (!d.length) return 0; var s = 0; d.forEach(function (p) { var r = p[1] - w * p[0] - b; s += r * r; }); return s / d.length; }

  /* ---------- number formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function fp(v, k) { var s = f(v, k); return v < 0 && s !== "0" ? "(" + s + ")" : s; }      // parenthesised for products
  function sgn(v, k) { var s = f(Math.abs(v), k); return (v < 0 ? "- " : "+ ") + s; }     // "+ 2" / "- 2"
  // "= 1.2" when the printed digits are the exact value, "\\approx 0.8372" when they are rounded
  function rounded(v, k) { return isFinite(v) && Math.abs(v - parseFloat(f(v, k))) > 1e-9 * Math.max(1, Math.abs(v)); }
  function rel(vals, k) { return vals.some(function (v) { return rounded(v, k); }) ? "\\approx " : "= "; }
  function eq(v, k, before) { return rel([v].concat(before || []), k) + f(v, k); }   // before: the numbers printed just before; if one is rounded, the sign is "\\approx" too
  // decimals needed so that the printed numbers really give the printed result (4 decimals)
  function dg(vals, calc, k) { return U.digits(vals, k == null ? 4 : k, 4, calc); }
  function ab(v) { return (rounded(v) ? "about " : "") + f(v); }                             // a number inside a sentence
  function sm(v, k) { var s = f(v, k); return s === "0" && v > 1e-9 ? "< " + Math.pow(10, -(k || 4)).toFixed(k || 4) : s; }   // a small error is not printed as 0
  function add(v) { return sum(v); }
  function gap(v) { return Math.abs(v[0] - v[1] - v[2]); }   // 0 for a printed sum v0 = v1 + v2
  function eqT(vals, k) { return vals.some(function (v) { return rounded(v, k); }) ? "≈ " : "= "; }   // the same for the labels in the picture
  function lineTex(w, b) { return "\\hat y " + rel([w, b]) + f(w) + "\\,x " + sgn(b); }

  /* ---------- layout ---------- */
  app.innerHTML =
    '<div id="lf-bar"></div>' +
    '<div class="lf-main">' +
    '  <div class="lf-plotbox"><svg id="lf-plot" viewBox="0 0 540 400" role="img" aria-label="Scatter plot with lines and residuals"></svg>' +
    '    <div class="st-legend" id="lf-legend"></div><div class="st-hint" id="lf-hint"></div></div>' +
    '  <div class="lf-exp"><div id="lf-card"></div></div>' +
    '</div>' +
    '<div class="st-sec" id="lf-hand"><h2>Fit it yourself</h2>' +
    '  <p id="lf-help">In steps 2–6, drag the two orange handles on the line in the picture above (in step 6 the line turns around the mean point). In every step you can use the sliders. The orange line is your guess. Try to make the total area of the squares as small as you can, then compare with the least-squares line.</p>' +
    '  <div class="st-cols"><div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label">Slope w</span><input type="range" id="lf-w" step="0.01"><span class="s2d-val" id="lf-wv"></span></div>' +
    '    <div class="s2d-row s2d-ctrl"><span class="s2d-label">Intercept b</span><input type="range" id="lf-b" step="0.01"><span class="s2d-val" id="lf-bv"></span></div>' +
    '    <div class="s2d-row"><button type="button" id="lf-snap">Show me the best line</button><button type="button" id="lf-guess">Back to the first guess</button></div>' +
    '    <div class="s2d-stats" id="lf-score"></div>' +
    '    <svg id="lf-bars" viewBox="0 0 320 120" class="lf-bars" aria-label="Squared residual of every point"></svg>' +
    '  </div><div>' +
    '    <canvas id="lf-bowl" width="360" height="300" class="lf-bowl" aria-label="Contour map of the mean squared error over slope and intercept"></canvas>' +
    '    <div class="st-hint" id="lf-bowlax"></div><div class="st-hint">The mean squared error of every possible line: each point of this map is one pair (w, b), i.e. one line. Darker rings = smaller error. ★ least squares, ● your line. Tap the map to try that line.</div>' +
    '  </div></div></div>' +
    '<div class="st-sec"><h2>Your own data</h2>' +
    '  <div class="s2d-row"><span class="s2d-label">Data</span><select id="lf-data"></select>' +
    '    <label><input type="checkbox" id="lf-add" checked> Tap the picture to add a point</label></div>' +
    '  <div class="s2d-row"><button type="button" id="lf-undo">Undo</button><button type="button" id="lf-clear">Clear all</button><button type="button" id="lf-reset">Reset data</button>' +
    '    <span class="st-hint">Drag any point to move it. Every number in the steps above is recomputed at once.</span></div>' +
    '</div>';
  var svg = app.querySelector("#lf-plot"), card = app.querySelector("#lf-card");
  var sel = app.querySelector("#lf-data");
  Object.keys(PRESETS).forEach(function (k) { var o = document.createElement("option"); o.value = k; o.textContent = PRESETS[k].label; sel.appendChild(o); });
  sel.value = dataKey;

  /* ---------- view (data -> pixels) ---------- */
  var PW = 540, PH = 400, ML = 46, MR = 14, MT = 14, MB = 40;
  function setSize() {   // a smaller drawing on phones, so that the labels stay readable
    var narrow = app.clientWidth < 560, pw = narrow ? 420 : 540, ph = narrow ? 380 : 400;
    if (pw === PW && ph === PH && svg.getAttribute("viewBox") === "0 0 " + PW + " " + PH) return false;
    PW = pw; PH = ph; svg.setAttribute("viewBox", "0 0 " + PW + " " + PH); return true;
  }
  window.addEventListener("resize", function () { if (setSize()) drawPlot(); });
  var view;
  function niceStep(span) { var raw = span / 6, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; }
  function setView() {
    var xs = data.map(function (p) { return p[0]; }), ys = data.map(function (p) { return p[1]; });
    var x0 = 0, x1 = 7, y0 = 0, y1 = 10;
    if (dataKey !== "students" && dataKey !== "outlier" && dataKey !== "samex" && data.length) {
      x0 = Math.min(0, Math.min.apply(null, xs)); x1 = Math.max.apply(null, xs); y0 = Math.min(0, Math.min.apply(null, ys)); y1 = Math.max.apply(null, ys);
      var px = (x1 - x0) * 0.08 || 1, py = (y1 - y0) * 0.12 || 1; x1 += px; y1 += py; if (x0 < 0) x0 -= px; if (y0 < 0) y0 -= py;
    } else if (!data.length) { x0 = 0; x1 = 10; y0 = 0; y1 = 10; }
    view = { x0: x0, x1: x1, y0: y0, y1: y1 };
  }
  function X(x) { return ML + (x - view.x0) / (view.x1 - view.x0) * (PW - ML - MR); }
  function Y(y) { return PH - MB - (y - view.y0) / (view.y1 - view.y0) * (PH - MT - MB); }
  function invX(px) { return view.x0 + (px - ML) / (PW - ML - MR) * (view.x1 - view.x0); }
  function invY(py) { return view.y0 + (PH - MB - py) / (PH - MT - MB) * (view.y1 - view.y0); }
  function yPx() { return (PH - MT - MB) / (view.y1 - view.y0); }   // pixels per y unit

  /* ---------- the steps ---------- */
  var F = null;
  function tableRows(cols, rows, sumRow) {
    var n = rows.length, show = rows, cut = false;
    if (n > 8) { show = rows.slice(0, 5); cut = true; }
    var h = '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>";
    show.forEach(function (r) { h += "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; });
    if (cut) h += "<tr>" + cols.map(function () { return "<td>⋮</td>"; }).join("") + "</tr>";
    if (sumRow) h += '<tr class="sum">' + sumRow.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>";
    return h + "</table></div>" + (cut ? '<div class="st-hint">Showing 5 of ' + n + " rows; the sums use all of them.</div>" : "");
  }
  function cls(v) { return v > 1e-12 ? "st-pos" : v < -1e-12 ? "st-neg" : ""; }
  function span(v, k) { return '<span class="' + cls(v) + '">' + f(v, k) + "</span>"; }
  function sumTex(vals, k) {   // "a + b - c" with at most 6 terms
    if (vals.length > 6) return "\\dots";
    return vals.map(function (v, i) { return i === 0 ? f(v, k) : (v < 0 ? " - " + f(-v, k) : " + " + f(v, k)); }).join("");
  }
  function sqDigits(vals) { return vals.length > 5 ? 2 : dg(vals, function (v) { return sum(v.map(function (r) { return r * r; })) / v.length; }, 2); }
  function sqSumTex(vals) {
    var k = sqDigits(vals);
    if (vals.length > 5) return "\\dots";
    return vals.map(function (v) { return fp(v, k) + "^2"; }).join(" + ");
  }

  function getSteps() {
    F = fit(data);
    var P = PRESETS[dataKey], n = data.length;
    if (dataKey !== "empty" && JSON.stringify(data) !== JSON.stringify(P.make())) P = Object.assign({}, P, { desc: "These are now your own points: you have changed the set “" + P.label + "”." });
    if (!F && n >= 2) {   // every x is the same: the two columns of X are multiples of each other
      var xv = data[0][0], sy1 = sum(data.map(function (p) { return p[1]; })), ym1 = sy1 / n, sst1 = sum(data.map(function (p) { return (p[1] - ym1) * (p[1] - ym1); }));
      return [
        { phase: "d", title: "Every point has the same x", show: { pts: true, fanAt: [xv, ym1] },
          text: P.desc + " Which slope is best? There is no answer. Every line through the mean point $(" + f(xv) + ",\\, " + f(ym1) + ")$ predicts the same value for these points, so all of them have the same error. The dashed lines are three of them.",
          tex: ["\\hat y_i = w\\cdot " + fp(xv) + " + b " + eq(ym1) + "\\ \\text{ for all } i", "\\text{MSE} " + rel([sst1]) + "\\frac{" + f(sst1) + "}{" + n + "} " + eq(sst1 / n, null, [sst1])] },
        { phase: "m", title: "The normal equation breaks down", show: { pts: true, fanAt: [xv, ym1] },
          text: "The first column of $X$ is now " + f(xv) + " times the column of ones, so the columns are <b>linearly dependent</b>. The determinant of $X^\\top X$ is zero, and the matrix has no inverse. The system still has solutions, but infinitely many: every pair $(w, b)$ on the line below. Solvers such as <code>lstsq</code> then pick the solution with the smallest $w^2 + b^2$.",
          tex: ["X^\\top X " + rel([n * xv * xv, n * xv]) + "\\begin{bmatrix} " + f(n * xv * xv) + " & " + f(n * xv) + " \\\\ " + f(n * xv) + " & " + n + " \\end{bmatrix}", "\\det " + rel([n * xv * xv, n * xv]) + f(n * xv * xv) + "\\cdot " + n + " - " + fp(n * xv) + "^2 = 0", fp(xv) + "\\,w + b " + eq(ym1)],
          html: '<button type="button" data-go="students">Back to the five students</button>' },
      ];
    }
    if (!F) {
      return [{ phase: "d", title: "Add at least two points", text: "Tap the picture to add points, or choose a data set below. One point is not enough to fix a line.", show: { pts: true } }];
    }
    var w = hand.w, b = hand.b, xs = F.xs, ys = F.ys;
    var gh = xs.map(function (x) { return w * x + b; }), gr = ys.map(function (y, i) { return y - gh[i]; });
    var gsse = sum(gr.map(function (r) { return r * r; })), gmse = gsse / n, over = function (v) { return v[0] / n; }, kg = dg([gsse], over);
    var k3 = n >= 3 ? 2 : 0;   // an example point for the residual step
    var S = [], flat = F.syy <= 1e-12, exact = F.sse <= 1e-12 * Math.max(1, F.syy);   // all y equal; all points on one line

    S.push({ phase: "d", title: "The data", show: { pts: true },
      text: P.desc + " We want a rule that predicts $y$ from $x$. The simplest rule is a straight line, $\\hat y = wx + b$: the <b>weight</b> $w$ is the slope (how much $\\hat y$ grows when $x$ grows by 1) and the <b>bias</b> $b$ is the intercept (the prediction at $x = 0$). Fitting means choosing $w$ and $b$.",
      html: tableRows(["i", "x", "y"], xs.map(function (x, i) { return [i + 1, f(x), f(ys[i])]; })) });

    S.push({ phase: "g", title: "A first guess", show: { pts: true, hand: true },
      text: "Before any formula, guess a line: here $\\hat y = " + f(w) + "x " + sgn(b) + "$ (the orange line; drag its handles or use <i>Fit it yourself</i> below and every number in these steps changes with it). The line gives a prediction $\\hat y_i$ for every point.",
      tex: ["\\hat y_i = w\\,x_i + b = " + f(w) + "\\cdot x_i " + sgn(b)],
      html: tableRows(["i", "x", "y", "ŷ = wx + b"], xs.map(function (x, i) { return [i + 1, f(x), f(ys[i]), f(gh[i])]; })) });

    S.push({ phase: "g", title: "How wrong is each prediction? The residuals", show: { pts: true, hand: true, resid: "hand" },
      text: "The <b>residual</b> $r_i = y_i - \\hat y_i$ is the vertical gap between a point and the line: <span class=\"st-pos\">positive (blue)</span> when the point lies above the line, <span class=\"st-neg\">negative (red)</span> when it lies below. Horizontal distance does not count: we predict $y$ from $x$, so only errors in $y$ matter.",
      tex: ["r_i = y_i - \\hat y_i", "r_{" + (k3 + 1) + "} = " + f(ys[k3]) + " - " + fp(gh[k3]) + " " + eq(gr[k3], null, [ys[k3], gh[k3]])],
      html: tableRows(["i", "y", "ŷ", "r = y − ŷ"], xs.map(function (x, i) { return [i + 1, f(ys[i]), f(gh[i]), span(gr[i])]; })) });

    S.push({ phase: "g", title: "Square them and average: the mean squared error", show: { pts: true, hand: true, resid: "hand", squares: "hand" },
      text: "Simply adding the residuals would let positive and negative errors cancel. Squaring makes every error count, and counts big errors much more: a residual of 2 costs 4, a residual of 3 costs 9. In the picture each square has side $|r_i|$, so its <b>area is $r_i^2$</b>. The average area is the <b>mean squared error</b> (MSE), our loss $L(w, b)$. Smaller is better.",
      tex: ["L(w, b) = \\frac{1}{n}\\sum_{i=1}^{n} r_i^2 = \\frac{1}{n}\\sum_{i=1}^{n} \\big(y_i - w x_i - b\\big)^2",
        "L(" + f(w) + ",\\," + f(b) + ") " + (n > 5 ? "= " : rel(gr, sqDigits(gr))) + "\\frac{" + sqSumTex(gr) + "}{" + n + "} " + rel([gsse], kg) + "\\frac{" + f(gsse, kg) + "}{" + n + "} " + eq(gmse, null, [gsse])],
      html: tableRows(["i", "r", "r²"], gr.map(function (r, i) { return [i + 1, span(r), f(r * r)]; }), ["sum", "", f(gsse)]) });

    var A = F.sxx0 / n, B2 = 2 * F.xm, C = -2 * F.sxy0 / n, D = -2 * F.ym, E0 = F.syy0 / n;
    S.push({ phase: "g", title: "Every line has its own error: a bowl", show: { pts: true, hand: true, best: false, squares: "hand", resid: "hand" },
      text: "Expand the square and average over the points. The MSE becomes a <b>quadratic function of $w$ and $b$</b>; its graph is a bowl. Every line is one point $(w, b)$ under the bowl, and the guess sits at height " + ab(gmse) + ". The contour map in <i>Fit it yourself</i> shows this bowl from above. The best line is the <b>bottom of the bowl</b>, where the bowl is flat in both directions: both partial derivatives are zero.",
      tex: ["\\begin{aligned} L(w,b) = {} & \\overline{x^2}\\,w^2 + 2\\bar x\\,wb + b^2 \\\\ & - 2\\,\\overline{xy}\\,w - 2\\bar y\\,b + \\overline{y^2} \\end{aligned}",
        "\\begin{aligned} L(w,b) " + rel([A, B2, C, D, E0]) + "{} & " + f(A) + "\\,w^2 " + sgn(B2) + "\\,wb + b^2 \\\\ & " + sgn(C) + "\\,w " + sgn(D) + "\\,b " + sgn(E0) + " \\end{aligned}",
        "\\text{check: } L(" + f(w) + ",\\," + f(b) + ") " + eq(A * w * w + B2 * w * b + b * b + C * w + D * b + E0)],
      after: "Here $\\overline{x^2}$ means the mean of the $x_i^2$, $\\overline{xy}$ the mean of the $x_i y_i$, and so on." });

    S.push({ phase: "v", title: "Set the slope in the b-direction to zero", show: { pts: true, mean: true, fan: true, hand: true, pivot: true },
      text: "Differentiate the MSE with respect to $b$ (chain rule: the derivative of $(\\dots)^2$ is $2(\\dots)$ times the derivative of the inside, which is $-1$) and set it to zero. The result says: <b>the best line passes through the mean point</b> $(\\bar x, \\bar y)$, whatever its slope. The picture shows the mean point and a few lines through it (dashed). Drag a handle of the orange line: in this step the line turns around the mean point. We still have to choose the slope.",
      tex: ["\\frac{\\partial L}{\\partial b} = -\\frac{2}{n}\\sum_{i=1}^{n}\\big(y_i - w x_i - b\\big) = -2\\big(\\bar y - w\\bar x - b\\big) = 0",
        "\\Rightarrow\\quad b = \\bar y - w\\,\\bar x",
        "\\bar x = \\frac{" + (n <= 6 ? sumTex(xs) : f(F.sx)) + "}{" + n + "} " + eq(F.xm), "\\bar y = \\frac{" + (n <= 6 ? sumTex(ys) : f(F.sy)) + "}{" + n + "} " + eq(F.ym),
        "b " + rel([F.ym, F.xm]) + f(F.ym) + " " + (F.xm < 0 ? "+ " + f(-F.xm) : "- " + f(F.xm)) + "\\,w"] });

    var prods = F.dx.map(function (v, i) { return v * F.dy[i]; }), sq = F.dx.map(function (v) { return v * v; });
    var kp = n > 6 ? 4 : dg(prods, add), kq = n > 6 ? 4 : dg(sq, add), ks = dg([F.sxy, F.sxx], function (v) { return v[0] / v[1]; }), kb = dg([F.ym, F.w, F.xm], function (v) { return v[0] - v[1] * v[2]; });
    S.push({ phase: "v", title: "Measure every point from the mean point", show: { pts: true, mean: true, rects: true },
      text: "Write each point as a deviation from the mean point: $x_i - \\bar x$ and $y_i - \\bar y$. Their product is the area of the rectangle between the point and the mean point, <span class=\"st-pos\">positive (blue)</span> for points up-right or down-left, <span class=\"st-neg\">negative (red)</span> for points up-left or down-right. If the blue area wins, $y$ tends to rise with $x$. The sum $S_{xy}$ measures this; $S_{xx}$ measures how spread out the $x$ values are.",
      tex: ["\\begin{aligned} S_{xy} &= \\sum_i (x_i - \\bar x)(y_i - \\bar y) \\\\ &" + (n > 6 ? "= " : rel(prods, kp)) + sumTex(prods, kp) + " \\\\ &" + eq(F.sxy, null, n > 6 ? [] : prods) + " \\end{aligned}",
        "\\begin{aligned} S_{xx} &= \\sum_i (x_i - \\bar x)^2 \\\\ &" + (n > 6 ? "= " : rel(sq, kq)) + sumTex(sq, kq) + " \\\\ &" + eq(F.sxx, null, n > 6 ? [] : sq) + " \\end{aligned}"],
      html: tableRows(["i", "x − x̄", "y − ȳ", "product", "(x − x̄)²"], F.dx.map(function (v, i) { return [i + 1, f(v), f(F.dy[i]), span(prods[i]), f(sq[i])]; }), ["sum", "0", "0", f(F.sxy), f(F.sxx)]) });

    S.push({ phase: "v", title: "Set the slope in the w-direction to zero", show: { pts: true, mean: true, rects: true },
      text: "Now differentiate with respect to $w$ (the inside now has derivative $-x_i$), set it to zero and put in $b = \\bar y - w\\bar x$. One trick finishes the job: the deviations add up to zero, $\\sum_i (y_i - \\bar y) - w\\sum_i (x_i - \\bar x) = 0$, so we may subtract $\\bar x$ times that zero and replace the front $x_i$ by $(x_i - \\bar x)$. What is left is the two sums of the previous step.",
      tex: ["\\frac{\\partial L}{\\partial w} = -\\frac{2}{n}\\sum_{i=1}^{n} x_i\\big(y_i - w x_i - b\\big) = 0",
        "\\sum_i x_i\\big[(y_i - \\bar y) - w(x_i - \\bar x)\\big] = 0",
        "\\sum_i (x_i - \\bar x)\\big[(y_i - \\bar y) - w(x_i - \\bar x)\\big] = 0",
        "S_{xy} - w\\,S_{xx} = 0\\quad\\Rightarrow\\quad w = \\frac{S_{xy}}{S_{xx}} " + rel([F.sxy, F.sxx], ks) + "\\frac{" + f(F.sxy, ks) + "}{" + f(F.sxx, ks) + "} " + eq(F.w, null, [F.sxy, F.sxx])] });

    S.push({ phase: "v", title: "The least-squares line", show: { pts: true, mean: true, best: true },
      text: "Put the slope back into $b = \\bar y - w\\bar x$. This is the line with the smallest possible MSE, the <b>least-squares</b> (closed-form) solution. " +
        (dataKey === "students" ? "In words: every extra hour of revision predicts " + ab(Math.abs(F.w)) + (F.w < 0 ? " fewer" : " more") + " points, and a student who does not revise is predicted to score " + ab(F.b) + "." : "The slope says how much $\\hat y$ changes when $x$ grows by 1."),
      tex: ["b = \\bar y - w\\,\\bar x " + rel([F.ym, F.w, F.xm], kb) + f(F.ym, kb) + " - " + fp(F.w, kb) + "\\cdot" + fp(F.xm, kb) + " " + eq(F.b, null, [F.ym, F.w, F.xm]), lineTex(F.w, F.b)] });

    var ke = dg([F.sse], over);
    var bh = xs.map(function (x) { return F.w * x + F.b; });
    var sr = sum(F.res), sxr = sum(F.res.map(function (r, i) { return r * xs[i]; }));
    S.push({ phase: "c", title: "Check: the residuals of the best line", show: { pts: true, best: true, resid: "best", squares: "best" },
      text: "The squares of the best line have a smaller total area than those of any other line, " + (f(gmse) === f(F.sse / data.length) ? "and your guess already sits on it" : "including your guess (MSE " + ab(gmse) + ")") + ". Two checks hold exactly: the residuals add up to zero, and so do the residuals times $x$. These are precisely the two equations $\\partial L/\\partial b = 0$ and $\\partial L/\\partial w = 0$ we solved.",
      tex: ["L(" + f(F.w) + ",\\," + f(F.b) + ") " + (n > 5 ? rel([F.w, F.b]) : (rounded(F.w) || rounded(F.b) ? "\\approx " : rel(F.res, sqDigits(F.res)))) + "\\frac{" + sqSumTex(F.res) + "}{" + n + "} " + rel([F.sse], ke) + "\\frac{" + f(F.sse, ke) + "}{" + n + "} " + eq(F.mse, null, [F.sse]),
        "\\sum_i r_i = " + f(sr), "\\sum_i x_i\\,r_i = " + f(sxr)],
      html: tableRows(["i", "y", "ŷ", "r", "r²"], xs.map(function (x, i) { return [i + 1, f(ys[i]), f(bh[i]), span(F.res[i]), f(F.res[i] * F.res[i])]; }), ["sum", "", "", f(sr), f(F.sse)]) });

    var k2 = flat ? 4 : dg([F.sse, F.sst], function (v) { return 1 - v[0] / v[1]; }), k4 = dg([F.sst, F.ssr, F.sse], gap), k5 = flat ? 4 : dg([F.sxy, F.sxx, F.syy], function (v) { return v[0] / Math.sqrt(v[1] * v[2]); });
    S.push({ phase: "c", title: "How good is the fit? R²", show: { pts: true, best: true, meanline: true, squares: "best", msquares: true },
      text: "Compare with the laziest possible model: always predict the mean $\\bar y$ (grey line, grey squares). Its total squared error $SST$ is all the variation in $y$. The line leaves only $SSE$ unexplained. The <b>coefficient of determination</b> $R^2$ is the share it explains: 1 is perfect, 0 is no better than the mean. For one feature, $R^2$ is the square of the correlation $r$.",
      tex: ["SST = \\sum_i (y_i - \\bar y)^2 " + eq(F.sst), "SSE = \\sum_i r_i^2 " + eq(F.sse)].concat(flat ? [] : [
        "R^2 = 1 - \\frac{SSE}{SST} " + rel([F.sse, F.sst], k2) + "1 - \\frac{" + f(F.sse, k2) + "}{" + f(F.sst, k2) + "} " + eq(F.r2, null, [F.sse, F.sst]),
        "\\underbrace{" + f(F.sst, k4) + "}_{SST} " + rel([F.sst, F.ssr, F.sse], k4) + "\\underbrace{" + f(F.ssr, k4) + "}_{\\text{explained}} + \\underbrace{" + f(F.sse, k4) + "}_{SSE\\text{ (left over)}}",
        "r = \\frac{S_{xy}}{\\sqrt{S_{xx}\\,S_{yy}}} " + rel([F.sxy, F.sxx, F.syy], k5) + "\\frac{" + f(F.sxy, k5) + "}{\\sqrt{" + f(F.sxx, k5) + "\\cdot " + f(F.syy, k5) + "}} " + eq(F.r, null, [F.sxy, F.sxx, F.syy]), "r^2 " + eq(F.r * F.r)]),
      after: flat ? "All your points have the same $y$, so there is no variation to explain. $SST$ is zero, and $R^2$ and $r$ would be $0/0$: they are <b>not defined</b>." : "" });

    // influence: refit without the point with the largest |residual|
    var kmax = 0; F.res.forEach(function (r, i) { if (Math.abs(r) > Math.abs(F.res[kmax])) kmax = i; });
    var ties = F.res.filter(function (r) { return Math.abs(Math.abs(r) - Math.abs(F.res[kmax])) < 1e-9; }).length;
    var rest = data.filter(function (p, i) { return i !== kmax; }), G = fit(rest), atMean = Math.abs(F.dx[kmax]) < 1e-9;
    function r2Tex(Q) { return isFinite(Q.r2) ? ",\\quad R^2 " + eq(Q.r2) : ""; }
    var tip = dataKey === "students" ? '<button type="button" data-go="outlier">Add the ill student (6 h, score 2)</button>' :
      dataKey === "outlier" ? '<button type="button" data-go="students">Back to the five students</button>' : "";
    S.push({ phase: "c", title: "One loud point: outliers", show: { pts: true, best: true, resid: "best", squares: "best", far: exact ? -1 : kmax },
      text: "Because errors are squared, the point furthest from the line has the biggest square, and it pulls the line towards itself. " +
        (exact ? "Here all points lie exactly on the line. Every residual is 0, so no point stands out. Drag one point away from the line to see its effect. "
          : (ties > 1 ? ties + " points share the largest residual in absolute value. Take point " + (kmax + 1) + " (ringed) with the residual " + ab(F.res[kmax]) + ". " : "Point " + (kmax + 1) + " (ringed) has the largest residual in absolute value, " + ab(F.res[kmax]) + ". ") +
        (G ? (atMean ? "Without it the slope stays " + ab(F.w) + ", because this point sits exactly at the mean $x$ and has no lever. The intercept becomes " + ab(G.b) + " instead of " + ab(F.b) + "."
          : f(G.w) === f(F.w) ? "Without it the slope stays almost the same, " + ab(F.w) + "." : "Without it the slope would be " + ab(G.w) + " instead of " + ab(F.w) + ".") +
          (isFinite(G.r2) && isFinite(F.r2) ? " $R^2$ would be " + ab(G.r2) + " instead of " + ab(F.r2) + ". " : " ") : "")) +
        "Always plot the data and look at the residuals before trusting a fitted line.",
      tex: exact || !G ? [lineTex(F.w, F.b)] : ["\\text{with point " + (kmax + 1) + ": } " + lineTex(F.w, F.b) + r2Tex(F), "\\text{without it: } " + lineTex(G.w, G.b) + r2Tex(G)],
      texLabel: exact || !G ? "The fit" : "The fit with and without that point",
      html: tip });

    // ----- phase 5: the same line from matrices
    function rowsTex(fn, m) { var a = [], k; for (k = 0; k < (m > 6 ? 3 : m); k++) a.push(fn(k)); if (m > 6) a.push(fn(-1)); return a.join(" \\\\ "); }
    var Xt = "\\begin{bmatrix} " + rowsTex(function (k) { return k < 0 ? "\\vdots & \\vdots" : f(xs[k]) + " & 1"; }, n) + " \\end{bmatrix}";
    var yt = "\\begin{bmatrix} " + rowsTex(function (k) { return k < 0 ? "\\vdots" : f(ys[k]); }, n) + " \\end{bmatrix}";
    var N11 = F.sxx0, N12 = F.sx, det = N11 * n - N12 * N12, c1 = F.sxy0, c2 = F.sy, kM = Math.max.apply(null, [function (v) { return v[0] * n - v[1] * v[1]; }, function (v) { return n * v[2] - v[1] * v[3]; }, function (v) { return v[0] * v[3] - v[1] * v[2]; },
        function (v) { return v[4] / v[6]; }, function (v) { return v[5] / v[6]; }].map(function (q) { return dg([N11, N12, c1, c2, n * c1 - N12 * c2, N11 * c2 - N12 * c1, det], q, 3); })), relM = rel([N11, N12, det, c1, c2, n * c1 - N12 * c2, N11 * c2 - N12 * c1], kM);
    var Mt = "\\begin{bmatrix} " + f(N11, kM) + " & " + f(N12, kM) + " \\\\ " + f(N12, kM) + " & " + n + " \\end{bmatrix}", vt = "\\begin{bmatrix} " + f(c1, kM) + " \\\\ " + f(c2, kM) + " \\end{bmatrix}";
    S.push({ phase: "m", title: "Write all points at once: the matrix X", show: { pts: true, best: true },
      text: "Now the same problem in one line. Put the inputs into the first column of a matrix $X$ and a <b>1</b> into the second, one row per point. The two unknowns form the vector $\\theta = (w, b)$. Row $i$ times $\\theta$ is $x_i w + 1\\cdot b$, the prediction for point $i$, so $X\\theta$ holds all " + n + " predictions.",
      tex: ["X = " + Xt + ",\\quad y = " + yt, "\\hat y = X\\theta,\\qquad \\theta = \\begin{bmatrix} w \\\\ b \\end{bmatrix}"], texLabel: "The data as matrices",
      after: "With more features $X$ simply gets more columns. Nothing else in the next steps changes." });

    S.push({ phase: "m", title: "Collect the sums: XᵀX and Xᵀy", show: { pts: true, best: true },
      text: "Setting the gradient of the squared error to zero gives the <b>normal equation</b> $X^\\top X\\,\\theta = X^\\top y$. Its entries are ordinary sums over the points: a column of $X$ times a column of $X$, or a column of $X$ times $y$. You have met all of them in the bowl step as means.",
      tex: ["X^\\top X = \\begin{bmatrix} \\sum x_i^2 & \\sum x_i \\\\ \\sum x_i & n \\end{bmatrix} " + rel([N11, N12], kM) + Mt, "X^\\top y = \\begin{bmatrix} \\sum x_i y_i \\\\ \\sum y_i \\end{bmatrix} " + rel([c1, c2], kM) + vt],
      html: tableRows(["i", "x", "y", "x²", "x·y"], xs.map(function (x, i) { return [i + 1, f(x), f(ys[i]), f(x * x), f(x * ys[i])]; }), ["sum", f(N12), f(c2), f(N11), f(c1)]) });

    S.push({ phase: "m", title: "Solve the normal equation", show: { pts: true, best: true, mean: true },
      text: "Two equations, two unknowns. The inverse of a 2 × 2 matrix swaps the diagonal, changes the sign of the other two entries and divides by the <b>determinant</b>. The result is the line you derived by hand. The determinant equals $n\\,S_{xx}$, so it is zero only when all $x$ are equal.",
      tex: ["\\det " + rel([N11, N12], kM) + f(N11, kM) + "\\cdot " + n + " - " + fp(N12, kM) + "^2 " + eq(det, kM, [N11, N12]), "\\det = n\\,S_{xx}",
        "\\begin{bmatrix} w \\\\ b \\end{bmatrix} " + relM + "\\frac{1}{" + f(det, kM) + "}\\begin{bmatrix} " + n + " & " + f(-N12, kM) + " \\\\ " + f(-N12, kM) + " & " + f(N11, kM) + " \\end{bmatrix} " + vt,
        "\\begin{bmatrix} w \\\\ b \\end{bmatrix} " + relM + "\\frac{1}{" + f(det, kM) + "}\\begin{bmatrix} " + f(n * c1 - N12 * c2, kM) + " \\\\ " + f(N11 * c2 - N12 * c1, kM) + " \\end{bmatrix} " + rel([F.w, F.b]) + "\\begin{bmatrix} " + f(F.w) + " \\\\ " + f(F.b) + " \\end{bmatrix}"],
      html: dataKey === "students" ? '<button type="button" data-go="samex">What if everyone revised 3 hours?</button>' : dataKey === "outlier" || dataKey === "noisy" || dataKey === "samex" ? '<button type="button" data-go="students">Back to the five students</button>' : "" });

    var d2 = Math.max(0, gsse - F.sse), k7 = dg([gsse, F.sse, d2], gap), k6 = flat ? 4 : dg([F.ssr, F.sst], function (v) { return v[0] / v[1]; });
    S.push({ phase: "m", title: "The geometry: the best fit is a projection", show: { proj: "guess" },
      text: "A new picture. The whole list of the " + n + " values $y_i$ is now <b>one point</b> $y$ (blue). Every line gives one list of predictions $X\\theta$, and all these lists together form a flat <b>plane</b> (grey). The orange point is your guess, the green point is the least-squares fit $\\hat y$: the point of the plane straight below $y$. The lengths are to scale. Drag the picture to turn it, or move the sliders in <i>Fit it yourself</i>.",
      tex: ["\\underbrace{\\lVert y - X\\theta\\rVert^2}_{" + f(gsse, k7) + "} " + rel([gsse, F.sse, d2], k7) + "\\underbrace{\\lVert y - \\hat y\\rVert^2}_{" + f(F.sse, k7) + "} + \\underbrace{\\lVert \\hat y - X\\theta\\rVert^2}_{" + f(d2, k7) + "}"], texLabel: f(d2, k7) === "0" ? "Pythagoras: your guess is the best fit, so the triangle has closed" : "Pythagoras: guess, best fit and data form a right triangle",
      after: "The first number is the squared error of your guess. It can never be smaller than the second one, because the third is never negative." + (exact ? " Here all points lie on one line, so $y$ itself lies in the plane and $\\hat y = y$." : ""),
      html: '<button type="button" data-walk="1">Walk my guess to the best line</button>' });

    S.push({ phase: "m", title: "“Normal” means perpendicular", show: { proj: "mean" },
      text: "The shortest way from $y$ to the plane meets it at a right angle. The residual vector $r = y - \\hat y$ is therefore perpendicular to both columns of $X$, and their products with $r$ are zero. That is the normal equation again: $X^\\top(y - X\\theta) = 0$. The grey point is the lazy model that predicts the mean for everyone; it forms the second right triangle, whose squared sides are $SST$, the explained part and $SSE$.",
      tex: ["X^\\top r = \\begin{bmatrix} \\sum x_i r_i \\\\ \\sum r_i \\end{bmatrix} = \\begin{bmatrix} " + f(sxr) + " \\\\ " + f(sr) + " \\end{bmatrix}",
        "\\underbrace{" + f(F.sst, k4) + "}_{\\lVert y - \\bar y\\mathbf 1\\rVert^2} " + rel([F.sst, F.ssr, F.sse], k4) + "\\underbrace{" + f(F.ssr, k4) + "}_{\\lVert \\hat y - \\bar y\\mathbf 1\\rVert^2} + \\underbrace{" + f(F.sse, k4) + "}_{\\lVert r\\rVert^2}"].concat(flat ? [] : ["R^2 = \\cos^2\\varphi " + rel([F.ssr, F.sst], k6) + "\\frac{" + f(F.ssr, k6) + "}{" + f(F.sst, k6) + "} " + eq(F.r2, null, [F.ssr, F.sst])]),
      after: flat ? "$\\mathbf 1$ is a list of ones. All your points have the same $y$, so the mean, the best fit and the data are the same point. There is no triangle, and $R^2$ is not defined." : "$\\mathbf 1$ is a list of ones, and $\\varphi$ is the angle at the grey point. " + (exact ? "Here all points lie on one line, so $r = 0$ and the triangle is completely flat." : "The better the fit, the flatter the triangle.") });
    return S;
  }

  /* ---------- drawing the picture ---------- */
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  var COL = { hand: "#d97706", best: "#16a34a", mean: "#7b8794", pos: "#2563eb", neg: "#c0392b" };
  var show = {}, dragging = null;
  function clipLine(w, b) {   // the line across the plot area
    var xa = view.x0, xb = view.x1;
    return [X(xa), Y(w * xa + b), X(xb), Y(w * xb + b)];
  }
  function handlePts() { var xa = view.x0 + 0.18 * (view.x1 - view.x0), xb = view.x0 + 0.82 * (view.x1 - view.x0); return [[xa, hand.w * xa + hand.b], [xb, hand.w * xb + hand.b]]; }
  /* The projection picture, to scale. The space of all score lists has n dimensions, but the ones vector, x and y span
   * only three: u = along 1, v = along the centred x, h = along the residual. Origin = the mean-only prediction ȳ·1.
   *   Xθ = ((w x̄ + b − ȳ)√n, w√Sxx, 0),  ŷ = (0, ŵ√Sxx, 0),  y = (0, ŵ√Sxx, √SSE). */
  var cam = { yaw: -0.65, pitch: 0.42 };
  function projPts(w, b) { var q = Math.sqrt(F.sxx); return { m: [0, 0, 0], fit: [0, F.w * q, 0], y: [0, F.w * q, Math.sqrt(F.sse)], g: [(w * F.xm + b - F.ym) * Math.sqrt(F.n), w * q, 0] }; }
  function drawProj() {
    el("rect", { x: 0, y: 0, width: PW, height: PH, fill: "#fff" });
    if (!F) return;
    var P = projPts(hand.w, hand.b), mode = show.proj, use = mode === "mean" ? [P.m, P.fit, P.y] : [P.g, P.fit, P.y];
    var lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    use.forEach(function (p) { for (var k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); } });
    var c = lo.map(function (v, k) { return (v + hi[k]) / 2; }), size = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6), half = size * 0.85, sc = Math.min(PW, PH) * 0.46 / size;
    var cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    function S2(p) { var a = p[0] - c[0], b = p[1] - c[1], h = p[2] - c[2], x = a * cy - b * sy, d = a * sy + b * cy; return [PW / 2 + sc * x, PH * 0.52 - sc * (h * cp + d * sp)]; }
    function seg(p, q, at) { var A = S2(p), B = S2(q); return el("line", Object.assign({ x1: A[0], y1: A[1], x2: B[0], y2: B[1], "stroke-linecap": "round" }, at)); }
    var cor = [[c[0] - half, c[1] - half, 0], [c[0] + half, c[1] - half, 0], [c[0] + half, c[1] + half, 0], [c[0] - half, c[1] + half, 0]];
    el("polygon", { points: cor.map(function (p) { return S2(p).map(function (v) { return v.toFixed(1); }).join(","); }).join(" "), fill: "#eef2f7", stroke: "#9aa5b1" });
    for (var k = 1; k < 6; k++) { var t = -half + 2 * half * k / 6; seg([c[0] + t, c[1] - half, 0], [c[0] + t, c[1] + half, 0], { stroke: "#d5dbe3" }); seg([c[0] - half, c[1] + t, 0], [c[0] + half, c[1] + t, 0], { stroke: "#d5dbe3" }); }
    var foot = mode === "mean" ? P.m : P.g, col = mode === "mean" ? COL.mean : COL.hand;
    seg(foot, P.fit, { stroke: COL.best, "stroke-width": 3 }); seg(foot, P.y, { stroke: col, "stroke-width": 2.5, "stroke-dasharray": "6 4" }); seg(P.fit, P.y, { stroke: COL.neg, "stroke-width": 3 });
    // right-angle mark at the foot of the residual
    var dv = [foot[0] - P.fit[0], foot[1] - P.fit[1]], dl = Math.hypot(dv[0], dv[1]), e = Math.min(size * 0.07, dl * 0.5, P.y[2] * 0.5);
    if (dl > size * 0.03 && e > 0) { var q1 = [P.fit[0] + dv[0] / dl * e, P.fit[1] + dv[1] / dl * e, 0], q2 = [q1[0], q1[1], e], q3 = [P.fit[0], P.fit[1], e]; seg(q1, q2, { stroke: "#1f2933", "stroke-width": 1.4 }); seg(q2, q3, { stroke: "#1f2933", "stroke-width": 1.4 }); }
    function lab(p, s, dx, dy, colr, an) { var A = S2(p); txt(A[0] + dx, A[1] + dy, s, { fill: colr, "font-size": 13, "font-weight": 700, "text-anchor": an || "start", "paint-order": "stroke", stroke: "#fff", "stroke-width": 4, "stroke-linejoin": "round" }); }
    function mid(p, q) { return [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2]; }
    function dot(p, colr) { var A = S2(p); el("circle", { cx: A[0], cy: A[1], r: 7, fill: colr, stroke: "#fff", "stroke-width": 2 }); }
    var left = S2(foot)[0] < S2(P.fit)[0], s1 = left ? 1 : -1, a1 = left ? "start" : "end", a2 = left ? "end" : "start";
    dot(foot, col); dot(P.fit, COL.best); dot(P.y, COL.pos);
    var g1 = S2(P.y), g2 = S2(P.fit), t = 16 * Math.max(0, 1 - Math.hypot(g1[0] - g2[0], g1[1] - g2[1]) / 44);   // seen from above the points coincide: spread the labels
    lab(P.y, "y (the data)", 10 * s1, -6 - t, COL.pos, a1);
    lab(P.fit, "ŷ (best fit)", 10 * s1, 18 + t, COL.best, a1);
    lab(mid(P.fit, P.y), "r, length √" + f(F.sse, 3), 9 * s1, 4, COL.neg, a1);
    var L2 = mode === "mean" ? F.sst : F.n * mse(data, hand.w, hand.b), far = mode === "mean" ? "mean only, ȳ·1" : "Xθ (your guess)";
    if (dl > size * 0.03) { lab(foot, far, 0, 24, col, "middle"); lab(mid(foot, P.y), "√" + f(L2, 3), -9 * s1, -6, col, a2); }
    var g = { "font-size": 11.5, fill: "#616e7c" };
    txt(10, 18, "Grey plane: all prediction lists Xθ, one point for each line (w, b).", g); txt(10, 34, "Lengths are to scale. Drag to turn the view.", g);
  }

  function drawPlot() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    svg.style.cursor = show.proj ? "grab" : "";
    if (show.proj) { drawProj(); drawLegend(); return; }
    el("defs", {}).innerHTML = '<clipPath id="lf-clip"><rect x="' + ML + '" y="' + MT + '" width="' + (PW - ML - MR) + '" height="' + (PH - MT - MB) + '"/></clipPath>';
    el("rect", { x: ML, y: MT, width: PW - ML - MR, height: PH - MT - MB, fill: "#fff", stroke: "#cbd2d9" });
    var P = PRESETS[dataKey], g = el("g", { "font-size": 11, fill: "#616e7c" });
    var sx = niceStep(view.x1 - view.x0), sy = niceStep(view.y1 - view.y0);
    for (var x = Math.ceil(view.x0 / sx) * sx; x <= view.x1 + 1e-9; x += sx) { el("line", { x1: X(x), x2: X(x), y1: MT, y2: PH - MB, stroke: "#eef0f2" }, g); txt(X(x), PH - MB + 14, f(x, 2), { "text-anchor": "middle" }, g); }
    for (var y = Math.ceil(view.y0 / sy) * sy; y <= view.y1 + 1e-9; y += sy) { el("line", { x1: ML, x2: PW - MR, y1: Y(y), y2: Y(y), stroke: "#eef0f2" }, g); txt(ML - 6, Y(y) + 4, f(y, 2), { "text-anchor": "end" }, g); }
    txt((ML + PW - MR) / 2, PH - 6, P.xl + " (x)", { "text-anchor": "middle", "font-size": 12, fill: "#52606d" });
    txt(12, (MT + PH - MB) / 2, P.yl + " (y)", { "text-anchor": "middle", "font-size": 12, fill: "#52606d", transform: "rotate(-90 12 " + (MT + PH - MB) / 2 + ")" });
    var c = el("g", { "clip-path": "url(#lf-clip)" });
    var Fd = F;
    // rectangles from the mean point
    if (show.rects && Fd) data.forEach(function (p, i) {
      var pr = Fd.dx[i] * Fd.dy[i], x1 = X(Fd.xm), y1 = Y(Fd.ym), x2 = X(p[0]), y2 = Y(p[1]);
      el("rect", { x: Math.min(x1, x2), y: Math.min(y1, y2), width: Math.abs(x2 - x1), height: Math.abs(y2 - y1), fill: pr >= 0 ? COL.pos : COL.neg, "fill-opacity": 0.13, stroke: pr >= 0 ? COL.pos : COL.neg, "stroke-opacity": 0.6, "stroke-dasharray": "3 2" }, c);
    });
    function squares(w, b, color, left) {
      data.forEach(function (p) {
        var r = p[1] - (w * p[0] + b), s = Math.abs(r) * yPx(), x = X(p[0]), yTop = Y(Math.max(p[1], w * p[0] + b));
        var goLeft = left ? x - s > ML : x + s > PW - MR;
        el("rect", { x: goLeft ? x - s : x, y: yTop, width: s, height: s, fill: color, "fill-opacity": 0.16, stroke: color, "stroke-opacity": 0.75 }, c);
      });
    }
    if (show.msquares && Fd) squares(0, Fd.ym, COL.mean, true);
    if (show.squares === "hand") squares(hand.w, hand.b, COL.hand);
    if (show.squares === "best" && Fd) squares(Fd.w, Fd.b, COL.best);
    if (show.fan && Fd) [-0.6, 0.4, 2.2].forEach(function (m) { var L = clipLine(m * (Fd.w || 1), Fd.ym - m * (Fd.w || 1) * Fd.xm); el("line", { x1: L[0], y1: L[1], x2: L[2], y2: L[3], stroke: "#9aa5b1", "stroke-width": 1.2, "stroke-dasharray": "5 4" }, c); });
    if (show.fanAt) [-1, 0.4, 1.6].forEach(function (m) { var L = clipLine(m, show.fanAt[1] - m * show.fanAt[0]); el("line", { x1: L[0], y1: L[1], x2: L[2], y2: L[3], stroke: COL.hand, "stroke-width": 1.8, "stroke-dasharray": "6 4" }, c); });
    if (show.meanline && Fd) { var M = clipLine(0, Fd.ym); el("line", { x1: M[0], y1: M[1], x2: M[2], y2: M[3], stroke: COL.mean, "stroke-width": 2, "stroke-dasharray": "6 4" }, c); txt(PW - MR - 4, Y(Fd.ym) - 5, "ȳ " + eqT([Fd.ym], 2) + f(Fd.ym, 2), { "text-anchor": "end", "font-size": 11, fill: COL.mean }, c); }
    function resid(w, b) {
      data.forEach(function (p) { var yh = w * p[0] + b, r = p[1] - yh; el("line", { x1: X(p[0]), x2: X(p[0]), y1: Y(p[1]), y2: Y(yh), stroke: r >= 0 ? COL.pos : COL.neg, "stroke-width": 2.4 }, c); });
    }
    if (show.resid === "hand") resid(hand.w, hand.b);
    if (show.resid === "best" && Fd) resid(Fd.w, Fd.b);
    if (show.hand) { var H = clipLine(hand.w, hand.b); el("line", { x1: H[0], y1: H[1], x2: H[2], y2: H[3], stroke: COL.hand, "stroke-width": 3 }, c); }
    if (show.best && Fd) { var Bl = clipLine(Fd.w, Fd.b); el("line", { x1: Bl[0], y1: Bl[1], x2: Bl[2], y2: Bl[3], stroke: COL.best, "stroke-width": 3 }, c); }
    // points
    data.forEach(function (p, i) {
      el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 6.5, fill: "#334e68", stroke: "#fff", "stroke-width": 1.5, "data-i": i, class: "lf-pt" });
      if (show.far === i) el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 13, fill: "none", stroke: COL.neg, "stroke-width": 2 });
      if (data.length <= 8) txt(X(p[0]) - 9, Y(p[1]) - 9, String(i + 1), { "font-size": 10, fill: "#7b8794", "text-anchor": "end" });
    });
    if (show.mean && Fd) {
      var mx = X(Fd.xm), my = Y(Fd.ym);
      el("line", { x1: mx - 9, x2: mx + 9, y1: my, y2: my, stroke: "#1f2933", "stroke-width": 2.5 }); el("line", { x1: mx, x2: mx, y1: my - 9, y2: my + 9, stroke: "#1f2933", "stroke-width": 2.5 });
      txt(mx + 10, my + 16, "(x̄, ȳ) " + eqT([Fd.xm, Fd.ym], 2) + "(" + f(Fd.xm, 2) + ", " + f(Fd.ym, 2) + ")", { "font-size": 11.5, fill: "#1f2933", "font-weight": 600 });
    }
    if (show.hand) handlePts().forEach(function (q, k) { el("circle", { cx: X(q[0]), cy: Y(q[1]), r: 9, fill: "#fff", stroke: COL.hand, "stroke-width": 3, class: "lf-h", "data-h": k }); });
    // equation labels
    var lab = el("g", { "font-size": 12.5, "font-weight": 600 }), ly = MT + 18;
    if (show.hand) { txt(ML + 8, ly, "guess: ŷ " + eqT([hand.w, hand.b], 2) + f(hand.w, 2) + "x " + (hand.b < 0 ? "− " + f(-hand.b, 2) : "+ " + f(hand.b, 2)) + "   MSE " + sm(mse(data, hand.w, hand.b), 3), { fill: COL.hand }, lab); ly += 17; }
    if (show.best && Fd) { txt(ML + 8, ly, "least squares: ŷ " + eqT([Fd.w, Fd.b], 3) + f(Fd.w, 3) + "x " + (Fd.b < 0 ? "− " + f(-Fd.b, 3) : "+ " + f(Fd.b, 3)) + "   MSE " + sm(Fd.mse, 3), { fill: COL.best }, lab); ly += 17; }
    if (show.meanline && Fd) txt(ML + 8, ly, "mean only: ŷ " + eqT([Fd.ym], 2) + f(Fd.ym, 2) + "   MSE " + f(Fd.sst / Fd.n, 3), { fill: COL.mean }, lab);
    drawLegend();
  }
  function drawLegend() {
    var items = [];
    if (show.hand) items.push('<span><i style="background:' + COL.hand + '"></i>your guess</span>');
    if (show.best) items.push('<span><i style="background:' + COL.best + '"></i>least-squares line</span>');
    if (show.meanline) items.push('<span><i style="background:' + COL.mean + '"></i>predict the mean</span>');
    if (show.resid) items.push('<span><i style="background:' + COL.pos + '"></i>positive residual</span><span><i style="background:' + COL.neg + '"></i>negative residual</span>');
    if (show.squares) items.push('<span><i class="sq" style="background:#e9ecef;border:1px solid #9aa5b1"></i>square of a residual (area = r²)</span>');
    if (show.rects) items.push('<span><i class="sq" style="background:#dbe7ff;border:1px dashed ' + COL.pos + '"></i>(x − x̄)(y − ȳ) &gt; 0</span><span><i class="sq" style="background:#fde2df;border:1px dashed ' + COL.neg + '"></i>&lt; 0</span>');
    if (show.proj) items = ['<span><i style="background:' + COL.pos + '"></i>y, the observed scores</span>', '<span><i style="background:' + COL.best + '"></i>best fit</span>', '<span><i style="background:' + COL.neg + '"></i>residual vector r</span>', show.proj === "mean" ? '<span><i style="background:' + COL.mean + '"></i>predict the mean</span>' : '<span><i style="background:' + COL.hand + '"></i>your guess</span>'];
    app.querySelector("#lf-legend").innerHTML = items.join("");
    if (show.proj) { app.querySelector("#lf-hint").textContent = "Drag to turn the view. The points move when you change the guess or the data below."; return; }
    app.querySelector("#lf-hint").textContent = app.querySelector("#lf-add").checked ? "Tap empty space to add a point; drag a point to move it." : "Drag a point to move it.";
  }

  /* ---------- "Fit it yourself" panel ---------- */
  var sW = app.querySelector("#lf-w"), sB = app.querySelector("#lf-b"), bowl = app.querySelector("#lf-bowl"), bowlRange = null, bowlImg = null;
  function setBowlRange() {
    if (!F) { bowlRange = null; sW.min = Math.min(-5, hand.w); sW.max = Math.max(5, hand.w); sB.min = Math.min(-5, hand.b); sB.max = Math.max(15, hand.b); return; }
    var dw = 1.25 * Math.max(Math.abs(F.w), 0.5, Math.abs(hand.w - F.w) * 1.15), sdy = Math.sqrt(F.syy / F.n) || 1;
    var db = Math.max(dw * Math.max(Math.abs(F.xm), 1) + 1.5 * sdy, Math.abs(hand.b - F.b) * 1.15);
    bowlRange = { w0: F.w - dw, w1: F.w + dw, b0: F.b - db, b1: F.b + db };
    sW.min = f(Math.min(bowlRange.w0, hand.w), 2); sW.max = f(Math.max(bowlRange.w1, hand.w), 2);
    sB.min = f(Math.min(bowlRange.b0, hand.b), 2); sB.max = f(Math.max(bowlRange.b1, hand.b), 2);
    // the contour image
    var Wc = bowl.width, Hc = bowl.height, ctx = bowl.getContext("2d"), img = ctx.createImageData(Wc, Hc), L = new Float64Array(Wc * Hc), Lmin = F.mse, Lmax = 0;
    for (var j = 0; j < Hc; j++) for (var i = 0; i < Wc; i++) {
      var w = bowlRange.w0 + (i + 0.5) / Wc * (bowlRange.w1 - bowlRange.w0), b = bowlRange.b1 - (j + 0.5) / Hc * (bowlRange.b1 - bowlRange.b0);
      var v = mse(data, w, b); L[j * Wc + i] = v; if (v > Lmax) Lmax = v;
    }
    var sc = (Lmax - Lmin) / 300 + 1e-12, den = Math.log(1 + (Lmax - Lmin) / sc);
    var lev = function (v) { return Math.min(13, Math.floor(Math.log(1 + (v - Lmin) / sc) / den * 14)); };
    for (var q = 0; q < Wc * Hc; q++) {
      var k = lev(L[q]), t = k / 14, edge = false, ii = q % Wc, jj = (q / Wc) | 0;
      if (ii > 0 && lev(L[q - 1]) !== k) edge = true; if (jj > 0 && lev(L[q - Wc]) !== k) edge = true;
      var r = Math.round(30 + 215 * t), g2 = Math.round(80 + 165 * t), bl = Math.round(140 + 110 * t);
      if (edge) { r *= 0.75; g2 *= 0.75; bl *= 0.8; }
      img.data[4 * q] = r; img.data[4 * q + 1] = g2; img.data[4 * q + 2] = bl; img.data[4 * q + 3] = 255;
    }
    bowlImg = img;
  }
  function drawBowl() {
    var ctx = bowl.getContext("2d");
    ctx.clearRect(0, 0, bowl.width, bowl.height);
    if (!bowlRange) { ctx.fillStyle = "#7b8794"; ctx.font = "13px system-ui"; ctx.fillText("Needs points with two different x values.", 20, 30); app.querySelector("#lf-bowlax").textContent = ""; return; }
    ctx.putImageData(bowlImg, 0, 0);
    var R = bowlRange, Wc = bowl.width, Hc = bowl.height;
    function bx(w) { return (w - R.w0) / (R.w1 - R.w0) * Wc; } function by(b) { return (R.b1 - b) / (R.b1 - R.b0) * Hc; }
    app.querySelector("#lf-bowlax").textContent = "Horizontal: slope w from " + f(R.w0, 2) + " to " + f(R.w1, 2) + ". Vertical: intercept b from " + f(R.b0, 2) + " (bottom) to " + f(R.b1, 2) + " (top).";
    // star = least squares
    ctx.save(); ctx.translate(bx(F.w), by(F.b)); ctx.fillStyle = COL.best; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.beginPath();
    for (var k = 0; k < 10; k++) { var a = -Math.PI / 2 + k * Math.PI / 5, rr = k % 2 ? 4 : 10; ctx.lineTo(rr * Math.cos(a), rr * Math.sin(a)); }
    ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore();
    ctx.beginPath(); ctx.arc(bx(hand.w), by(hand.b), 6.5, 0, 2 * Math.PI); ctx.fillStyle = COL.hand; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
  }
  function drawHandPanel() {
    sW.value = hand.w; sB.value = hand.b;
    app.querySelector("#lf-wv").textContent = f(hand.w, 2); app.querySelector("#lf-bv").textContent = f(hand.b, 2);
    var m = mse(data, hand.w, hand.b), sc = app.querySelector("#lf-score"), bars = app.querySelector("#lf-bars");
    if (!F) { sc.innerHTML = "There is no single best line for these points."; bars.innerHTML = ""; drawBowl(); return; }
    var ratio = m / Math.max(F.mse, 1e-12);
    sc.innerHTML = "Your line: MSE <b>" + sm(m) + "</b> &nbsp; least squares: <b>" + sm(F.mse) + "</b><br>" +
      (F.mse < 1e-9 ? (m < 1e-6 ? "<b style=\"color:#16723a\">You found the least-squares line.</b>" : "The best line hits every point, so its error is 0.") : ratio < 1.0005 ? "<b style=\"color:#16723a\">You found the least-squares line.</b>" : ratio < 1.05 ? "Within 5% of the best line, very close." : "Your error is " + f(ratio, 2) + " × the smallest possible.");
    var n = data.length, W = 320, Hb = 120, bw = Math.min(40, (W - 20) / Math.max(n, 1)), mx = 0;
    var rs = data.map(function (p) { var r = p[1] - hand.w * p[0] - hand.b; return r * r; }), rb = data.map(function (p, i) { return F.res[i] * F.res[i]; });
    rs.concat(rb).forEach(function (v) { if (v > mx) mx = v; }); mx = mx || 1;
    var h = '<text x="4" y="11" font-size="10" fill="#7b8794">r² of each point: orange = your line, green = least squares</text>';
    rs.forEach(function (v, i) {
      var x0 = 10 + i * (W - 20) / n, hh = v / mx * (Hb - 30), hb = rb[i] / mx * (Hb - 30);
      h += '<rect x="' + x0 + '" y="' + (Hb - 12 - hh) + '" width="' + bw * 0.45 + '" height="' + hh + '" fill="' + COL.hand + '"/>';
      h += '<rect x="' + (x0 + bw * 0.47) + '" y="' + (Hb - 12 - hb) + '" width="' + bw * 0.45 + '" height="' + hb + '" fill="' + COL.best + '"/>';
      if (n <= 12) h += '<text x="' + (x0 + bw * 0.46) + '" y="' + (Hb - 1) + '" font-size="9" text-anchor="middle" fill="#7b8794">' + (i + 1) + "</text>";
    });
    bars.innerHTML = h;
    drawBowl();
  }

  /* ---------- interaction ---------- */
  var stepper;
  function redraw(rebuildSteps) {
    if (rebuildSteps) { stepper.refresh(); return; }   // refresh calls onStep, which redraws
    drawPlot(); drawHandPanel();
  }
  function remember(before) { history.push([before, view]); }   // the points and the axes before a change
  function changedData() { setView(); F = fit(data); setBowlRange(); stepper.refresh(); }
  function setHand(w, b, quiet) {
    if (walking) { clearInterval(walking); walking = null; }
    hand.w = w; hand.b = b;
    stepper.refresh();   // every step may print a number of the guess, so all cards are rebuilt
    if (!quiet && bowlRange && (w < bowlRange.w0 || w > bowlRange.w1 || b < bowlRange.b0 || b > bowlRange.b1)) { setBowlRange(); drawHandPanel(); }
  }
  function svgPt(ev) { var r = svg.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * PW, (ev.clientY - r.top) / r.height * PH]; }
  svg.addEventListener("pointerdown", function (ev) {
    ev.preventDefault();
    if (show.proj) { dragging = { turn: [ev.clientX, ev.clientY, cam.yaw, cam.pitch] }; svg.setPointerCapture(ev.pointerId); return; }
    var p = svgPt(ev), best = null, bd = 1e9;
    if (show.hand) handlePts().forEach(function (q, k) { var d = Math.hypot(X(q[0]) - p[0], Y(q[1]) - p[1]); if (d < 18 && d < bd) { bd = d; best = { h: k }; } });
    if (!best) data.forEach(function (q, i) { var d = Math.hypot(X(q[0]) - p[0], Y(q[1]) - p[1]); if (d < 14 && d < bd) { bd = d; best = { i: i }; } });
    if (!best) {
      if (!app.querySelector("#lf-add").checked) return;
      if (p[0] < ML || p[0] > PW - MR || p[1] < MT || p[1] > PH - MB) return;
      remember(JSON.stringify(data)); data.push([round(invX(p[0]), 2), round(invY(p[1]), 2)]);
      F = fit(data); setBowlRange(); stepper.refresh(); return;
    }
    if (best.i != null) best.before = JSON.stringify(data);   // Undo gets an entry only if the point really moves
    dragging = best; svg.setPointerCapture(ev.pointerId); ev.preventDefault();
  });
  svg.addEventListener("pointermove", function (ev) {
    if (!dragging) return;
    if (dragging.turn) {
      cam.yaw = dragging.turn[2] + (ev.clientX - dragging.turn[0]) * 0.01; cam.pitch = Math.max(0.08, Math.min(1.5708, dragging.turn[3] + (ev.clientY - dragging.turn[1]) * 0.008));
      if (show.proj) drawPlot(); return;
    }
    var p = svgPt(ev), x = Math.max(view.x0, Math.min(view.x1, invX(p[0]))), y = Math.max(view.y0, Math.min(view.y1, invY(p[1])));
    if (dragging.h != null) {
      var hp = handlePts(), other = hp[1 - dragging.h], xa = dragging.h === 0 ? hp[0][0] : hp[1][0];
      if (show.pivot && F) {   // step 6: the line turns around the mean point
        if (Math.abs(xa - F.xm) < 0.05 * (view.x1 - view.x0)) return;
        var wp = round((y - F.ym) / (xa - F.xm), 2); setHand(wp, round(F.ym - wp * F.xm, 4), true); return;
      }
      var w = (y - other[1]) / (xa - other[0]), b = y - w * xa;
      setHand(round(w, 2), round(b, 2), true);
    } else { if (dragging.before) { remember(dragging.before); dragging.before = null; } data[dragging.i] = [round(x, 2), round(y, 2)]; F = fit(data); stepper.refresh(); }
  });
  function endDrag() { if (dragging && !dragging.turn) { if (dragging.i != null) { setBowlRange(); drawHandPanel(); } else { setBowlRange(); drawHandPanel(); } } dragging = null; }
  svg.addEventListener("pointerup", endDrag); svg.addEventListener("pointercancel", endDrag);
  sW.addEventListener("input", function () { setHand(parseFloat(sW.value), hand.b, true); });
  sB.addEventListener("input", function () { setHand(hand.w, parseFloat(sB.value), true); });
  bowl.addEventListener("pointerdown", function (ev) {
    if (!bowlRange) return;
    var r = bowl.getBoundingClientRect(), u = (ev.clientX - r.left) / r.width, v = (ev.clientY - r.top) / r.height;
    setHand(round(bowlRange.w0 + u * (bowlRange.w1 - bowlRange.w0), 2), round(bowlRange.b1 - v * (bowlRange.b1 - bowlRange.b0), 2), true);
  });
  app.querySelector("#lf-snap").addEventListener("click", function () { if (F) setHand(round(F.w, 4), round(F.b, 4)); });
  app.querySelector("#lf-guess").addEventListener("click", function () { setHand(GUESS0.w, GUESS0.b); });
  sel.addEventListener("change", function () { loadPreset(sel.value); });
  app.querySelector("#lf-add").addEventListener("change", drawLegend);
  app.querySelector("#lf-undo").addEventListener("click", function () { if (!history.length) return; var h = history.pop(); data = JSON.parse(h[0]); view = h[1]; F = fit(data); setBowlRange(); stepper.refresh(); });
  app.querySelector("#lf-clear").addEventListener("click", function () { if (!data.length) return; remember(JSON.stringify(data)); data = []; changedData(); });
  app.querySelector("#lf-reset").addEventListener("click", function () { loadPreset(dataKey); });
  card.addEventListener("click", function (ev) { var t = ev.target.closest("[data-go]"); if (t) goPreset(t.getAttribute("data-go")); if (ev.target.closest("[data-walk]")) walk(); });
  var walking = null;
  function walk() {   // slide the guess to the least-squares line in 40 frames
    if (!F || walking) return;
    if (Math.abs(hand.w - F.w) + Math.abs(hand.b - F.b) < 1e-3) { hand.w = GUESS0.w; hand.b = GUESS0.b; }
    var w0 = hand.w, b0 = hand.b, k = 0, key = dataKey;
    walking = setInterval(function () {
      k++; var q = k / 40, s = q * q * (3 - 2 * q);
      if (!F || key !== dataKey) { clearInterval(walking); walking = null; return; }
      hand.w = round(w0 + (F.w - w0) * s, 4); hand.b = round(b0 + (F.b - b0) * s, 4);
      stepper.refresh();   // the card shows the numbers of the moving guess
      if (k >= 40) { clearInterval(walking); walking = null; stepper.refresh(); }
    }, 45);
  }
  function loadPreset(k) {
    dataKey = k; sel.value = k; history = []; data = PRESETS[k].make();
    if (k === "noisy") { hand.w = 0.5; hand.b = 3; } else if (k === "students" || k === "outlier") { hand.w = GUESS0.w; hand.b = GUESS0.b; }
    changedData();
  }

  function goPreset(k) {   // the buttons in the card: "same x" starts at its first step and comes back to the step it was opened from
    var from = dataKey; loadPreset(k);
    if (k === "samex") stepper.go(0);
    else if (from === "samex") stepper.go(getSteps().map(function (s) { return s.title; }).indexOf("Solve the normal equation"));
  }

  var help0 = app.querySelector("#lf-help").innerHTML;
  function controls() {   // without a unique best line, the buttons that need one are switched off
    app.querySelector("#lf-help").innerHTML = F ? help0 : "These points have no single best line, so there is nothing to compare your guess with. Add points with different $x$ values, or choose another data set below.".replace(/\$x\$/, "<i>x</i>");
    app.querySelector("#lf-snap").disabled = !F; app.querySelector("#lf-undo").disabled = !history.length;
    var has = getSteps().map(function (s) { return s.phase; });
    app.querySelectorAll("#lf-bar .st-ph").forEach(function (b) { b.disabled = has.indexOf(b.getAttribute("data-k")) < 0; b.style.opacity = b.disabled ? 0.4 : ""; });
  }

  setSize(); setView(); F = fit(data); setBowlRange();
  stepper = Stepper({
    bar: app.querySelector("#lf-bar"), card: card, cardLabel: "Formula",
    phases: [{ key: "d", label: "1 · The data" }, { key: "g", label: "2 · Guess and measure" }, { key: "v", label: "3 · Derive the best line" }, { key: "c", label: "4 · Check the fit" }, { key: "m", label: "5 · The normal equation" }],
    getSteps: getSteps, playMs: 3400,
    onStep: function (i, s) { show = s.show || {}; drawPlot(); drawHandPanel(); controls(); },
  });
  window.addEventListener("hashchange", function () {
    var h = U.readHash();
    if (h.data && PRESETS[h.data] && h.data !== dataKey) loadPreset(h.data);
  });
  window.LinfitApi = { fit: fit, mse: mse, getData: function () { return data; }, setData: function (d) { data = d; changedData(); }, steps: function () { return getSteps(); }, hand: hand, setHand: setHand, projPts: projPts, cam: cam, stepper: function () { return stepper; } };
}
