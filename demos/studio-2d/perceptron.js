/* The perceptron, step by step: a weighted sum and a sign, the line and its normal vector w, the learning rule
 * w <- w + y x, b <- b + y applied one mistake at a time, training from zero until an epoch has no mistakes,
 * the convergence theorem with its numbers (radius R, margin gamma, at most (R / gamma)^2 mistakes) and its
 * two-line proof, XOR (the weights return to zero after every epoch, so it never stops) and the product
 * feature x1 x2 that makes XOR separable.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Every number is recomputed from the current points; demo-builds/check_perceptron.py checks the training runs
 * against a NumPy re-implementation and scikit-learn's Perceptron, and the margin against SciPy.
 * URL hash: #step=N, #data=example|blobs|overlap|xor|empty, #feat=1 (extra feature x1 x2).
 */
function PerceptronDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data ---------- */
  function lcg(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { var u = Math.max(1e-12, r()), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function r1(v) { return Math.round(v * 10) / 10; }
  var EXAMPLE = [[2, 4, 1], [5, 5, 1], [6, 2, -1], [6, 1, -1], [0, 2, 1], [0, 5, 1], [6, 3, -1], [5, 2, -1]];
  var XOR = [[0, 0, -1], [0, 1, 1], [1, 0, 1], [1, 1, -1]];
  var V8 = { lo: -1, hi: 7, tick: 1 }, VX = { lo: -0.5, hi: 1.5, tick: 0.5 };
  function clouds(seed, c, sd) {
    var r = lcg(seed), d = [];
    for (var i = 0; i < 40; i++) { var k = i % 2; d.push([r1(Math.min(6.5, Math.max(-0.5, c[k][0] + sd * gauss(r)))), r1(Math.min(6.5, Math.max(-0.5, c[k][1] + sd * gauss(r)))), k ? -1 : 1]); }
    return d;
  }
  var PRESETS = {
    example: { label: "Eight points (the running example)", view: V8, make: function () { return EXAMPLE.map(function (p) { return p.slice(); }); } },
    blobs: { label: "40 points, two clouds a line can split", view: V8, make: function () { return clouds(24, [[2, 4.2], [4.2, 2]], 0.9); } },
    overlap: { label: "40 points, overlapping clouds", view: V8, make: function () { return clouds(4, [[2.4, 3.8], [3.8, 2.4]], 0.9); } },
    xor: { label: "XOR: four corners", view: VX, make: function () { return XOR.map(function (p) { return p.slice(); }); } },
    empty: { label: "Empty: tap to add your own", view: V8, make: function () { return []; } },
  };
  var hash = U.readHash();
  var dataKey = PRESETS[hash.data] ? hash.data : "example";
  var data = PRESETS[dataKey].make();
  var useF = hash.feat === "1";
  var GUESS = { w: [-1, 1], b: -1 };           // the first guess: s = -x1 + x2 - 1
  function guessFor(ft) { return ft ? { w: [-1, 1, 0], b: -1 } : GUESS; }
  var undo = [];

  /* ---------- the maths ---------- */
  function phi(p, ft) { return ft ? [p[0], p[1], p[0] * p[1]] : [p[0], p[1]]; }
  function dot(a, c) { var s = 0; for (var j = 0; j < a.length; j++) s += a[j] * c[j]; return s; }
  function norm(a) { return Math.sqrt(dot(a, a)); }
  function score(M, p, ft) { return dot(M.w, phi(p, ft)) + M.b; }
  function zero(ft) { return { w: ft ? [0, 0, 0] : [0, 0], b: 0 }; }
  function isZero(M) { return M.b === 0 && M.w.every(function (v) { return v === 0; }); }
  function check(M, p, ft) {          // one application of the rule (learning rate 1): update only if y s <= 0
    var s = score(M, p, ft);
    if (p[2] * s > 0) return { s: s, mistake: false, M: M };
    var x = phi(p, ft);
    return { s: s, mistake: true, M: { w: M.w.map(function (v, j) { return v + p[2] * x[j]; }), b: M.b + p[2] } };
  }
  function wrong(d, M, ft) { var w = []; d.forEach(function (p, i) { if (p[2] * score(M, p, ft) <= 0) w.push(i); }); return w; }
  var MAXEP = 1000;
  // passes over the points in their order until one epoch makes no mistake; stops early when the weights at the end
  // of an epoch repeat an earlier state (then the run repeats itself for ever: a proof that it never stops)
  function train(d, ft, maxEp) {
    var M = zero(ft), ups = [], eps = [], seen = {}, status = "max", rep = null;
    if (!d.length) return { M: M, ups: ups, eps: eps, status: "empty" };
    seen[JSON.stringify(M)] = 0;
    for (var e = 1; e <= (maxEp || MAXEP); e++) {
      var m = 0;
      for (var i = 0; i < d.length; i++) { var c = check(M, d[i], ft); if (c.mistake) { ups.push({ ep: e, i: i, s: c.s, old: M, M: c.M }); M = c.M; m++; } }
      eps.push(m);
      if (!m) { status = "converged"; break; }
      var key = JSON.stringify(M);
      if (key in seen) { status = "cycle"; rep = { from: seen[key], to: e }; break; }
      seen[key] = e;
    }
    return { M: M, ups: ups, eps: eps, status: status, rep: rep };
  }
  // the best separating direction in the augmented space (x, 1): the unit vector u = (w, b) with the largest
  // smallest y u.(x, 1). Hard-margin problem min |v|^2 s.t. y v.(x, 1) >= 1, solved by dual coordinate ascent;
  // gamma = 1 / |v|. Only called on data the perceptron has separated.
  function maxMargin(d, ft) {
    var X = d.map(function (p) { return phi(p, ft).concat([1]); }), y = d.map(function (p) { return p[2]; }), n = d.length, D = X[0].length;
    var a = new Array(n).fill(0), v = new Array(D).fill(0), q = X.map(function (x) { return dot(x, x); }), it, i, j;
    for (it = 0; it < 20000; it++) {
      var md = 0;
      for (i = 0; i < n; i++) {
        var an = Math.max(0, a[i] + (1 - y[i] * dot(v, X[i])) / q[i]), da = an - a[i];
        if (da !== 0) { for (j = 0; j < D; j++) v[j] += da * y[i] * X[i][j]; a[i] = an; md = Math.max(md, Math.abs(da) * Math.sqrt(q[i])); }
      }
      if (md < 1e-13) break;
      if (norm(v) > 1e9) return null;
    }
    // polish: the optimum is fixed by at most D active constraints. Solve the KKT conditions exactly for every
    // subset (size 1..D) of the 12 points nearest the approximate boundary; keep the shortest feasible v.
    var Arow = X.map(function (x, k) { return x.map(function (t) { return y[k] * t; }); });
    var cand = Arow.map(function (r, k) { return [dot(r, v), k]; }).sort(function (p1, p2) { return p1[0] - p2[0]; }).slice(0, 12).map(function (q2) { return q2[1]; });
    var bestV = null, bestN = Infinity;
    (function rec(start, S) {
      if (S.length) {
        var G = S.map(function (i1) { return S.map(function (i2) { return dot(Arow[i1], Arow[i2]); }); }), lam = solveSmall(G, S.map(function () { return 1; }));
        if (lam && lam.every(function (l) { return l > -1e-12; })) {
          var vv = new Array(D).fill(0); S.forEach(function (i1, t) { for (var j2 = 0; j2 < D; j2++) vv[j2] += lam[t] * Arow[i1][j2]; });
          var nn = norm(vv);
          if (nn < bestN && Arow.every(function (r) { return dot(r, vv) >= 1 - 1e-9; })) { bestN = nn; bestV = vv; }
        }
      }
      if (S.length === D) return;
      for (var c2 = start; c2 < cand.length; c2++) rec(c2 + 1, S.concat([cand[c2]]));
    })(0, []);
    if (bestV) v = bestV;
    var nv = norm(v), u = v.map(function (t) { return t / nv; }), g = Infinity, R = 0;
    for (i = 0; i < n; i++) { g = Math.min(g, y[i] * dot(u, X[i])); R = Math.max(R, Math.sqrt(q[i])); }
    return { u: u, gamma: g, R: R, bound: (R / g) * (R / g), sv: a.map(function (t, k) { return t > 1e-9 ? k : -1; }).filter(function (k) { return k >= 0; }) };
  }
  function solveSmall(A, rhs) {      // Gaussian elimination with partial pivoting (systems of at most 4 equations)
    var n = rhs.length, M = A.map(function (r, i) { return r.concat([rhs[i]]); }), i, j, k;
    for (i = 0; i < n; i++) {
      var piv = i; for (k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[piv][i])) piv = k;
      var t = M[i]; M[i] = M[piv]; M[piv] = t;
      if (Math.abs(M[i][i]) < 1e-12) return null;
      for (k = i + 1; k < n; k++) { var c = M[k][i] / M[i][i]; for (j = i; j <= n; j++) M[k][j] -= c * M[i][j]; }
    }
    var x = new Array(n);
    for (i = n - 1; i >= 0; i--) { var s = M[i][n]; for (j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / M[i][i]; }
    return x;
  }
  function aug(M) { return M.w.concat([M.b]); }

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
  function vecT(a, k) { return "(" + a.map(function (v) { return f(v, k); }).join(", ") + ")"; }
  function lin(M, ft) {   // "w1 x1 + w2 x2 (+ w3 x1 x2) + b" in TeX
    var s = "", parts = [[M.w[0], "x_1"], [M.w[1], "x_2"]];
    if (ft) parts.push([M.w[2], "x_1 x_2"]);
    parts.forEach(function (q) { if (Math.abs(q[0]) < 5e-13) return; var a = Math.abs(q[0]), c = Math.abs(a - 1) < 1e-12 ? "" : f(a, 3); s += (s ? (q[0] < 0 ? " - " : " + ") : (q[0] < 0 ? "-" : "")) + c + q[1]; });
    if (Math.abs(M.b) > 5e-13 || !s) s += s ? (M.b < 0 ? " - " : " + ") + f(Math.abs(M.b), 3) : f(M.b, 3);
    return s;
  }
  function sTex(M, p, ft, s) {   // "s = w1·x1 + w2·x2 (+ w3·x1x2) + b = value" with the numbers filled in
    var x = phi(p, ft), t = M.w.map(function (w, j) { return fp(w) + "\\cdot " + fp(x[j], 2); }).join(" + ") + " + " + fp(M.b);
    return "s = \\mathbf w^\\top \\mathbf x + b = " + t + " = " + f(s);
  }
  function pt(p) { return "(" + f(p[0], 2) + ", " + f(p[1], 2) + ")"; }
  function lab(y) { return y > 0 ? "+1" : "−1"; }
  function list(a) { a = a.map(function (i) { return i + 1; }); return a.length < 2 ? String(a[0]) : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]; }

  /* ---------- layout ---------- */
  var BLUE = "#1d4ed8", RED = "#b42318", INK = "#1f2933", MUTED = "#7b8794", PURPLE = "#7c3aed", AMBER = "#d97706", GREEN = "#16a34a";
  var LIGHT = { 1: [208, 220, 248], "-1": [247, 211, 207] };
  function ccol(y) { return y > 0 ? BLUE : RED; }
  app.innerHTML =
    '<div id="pc-bar"></div>' +
    '<div class="pc-main">' +
    '  <div class="pc-plotbox"><svg id="pc-plot" viewBox="0 0 420 410" role="img" aria-label="Points of two classes with the perceptron\'s line and regions, or the two quantities of the convergence proof"></svg>' +
    '    <div class="st-legend" id="pc-legend"></div></div>' +
    '  <div class="pc-exp"><div id="pc-card"></div></div>' +
    '</div>' +
    '<div class="st-sec" id="pc-play"><h2>Train it yourself</h2>' +
    '  <p>The perceptron rule from all-zero weights on the points in the picture, one point at a time in their numbered order. A ringed point was just checked; after a mistake the dashed line shows where the line was before.</p>' +
    '  <div class="st-cols"><div>' +
    '    <div class="s2d-row"><button type="button" id="pc-one">Check one point</button><button type="button" id="pc-ep">One epoch</button><button type="button" id="pc-all">Until no mistakes</button><button type="button" id="pc-zero">Back to zero</button></div>' +
    '    <div class="s2d-row"><label><input type="checkbox" id="pc-feat"> Add the feature x₁·x₂ (a third weight)</label></div>' +
    '    <div class="s2d-stats" id="pc-tstat"></div>' +
    '  </div><div>' +
    '    <svg id="pc-curve" viewBox="0 0 340 150" class="pc-small" aria-label="Mistakes in each epoch"></svg>' +
    '  </div></div></div>' +
    '<div class="st-sec"><h2>Your own data</h2>' +
    '  <div class="s2d-row"><span class="s2d-label">Data</span><select id="pc-data"></select></div>' +
    '  <div class="s2d-row"><label><input type="checkbox" id="pc-add" checked> Tap the picture to add a point with label</label> <select id="pc-cls"><option value="1">+1 (blue)</option><option value="-1">−1 (red)</option></select>' +
    '    <button type="button" id="pc-undo">Undo</button><button type="button" id="pc-reset">Reset data</button></div>' +
    '  <div class="st-hint">Every step is recomputed when the points change, except the last two, which always use the four XOR corners.</div>' +
    '</div>';
  var svg = app.querySelector("#pc-plot"), card = app.querySelector("#pc-card"), sel = app.querySelector("#pc-data");
  Object.keys(PRESETS).forEach(function (k) { var o = document.createElement("option"); o.value = k; o.textContent = PRESETS[k].label; sel.appendChild(o); });
  sel.value = dataKey; app.querySelector("#pc-feat").checked = useF;
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }

  /* ---------- view ---------- */
  var PW = 420, PH = 410, ML = 44, MR = 12, MT = 12, MB = 38, VW = PRESETS[dataKey].view;
  function X(x) { return ML + (x - VW.lo) / (VW.hi - VW.lo) * (PW - ML - MR); }
  function Y(y) { return PH - MB - (y - VW.lo) / (VW.hi - VW.lo) * (PH - MT - MB); }
  function invX(px) { return VW.lo + (px - ML) / (PW - ML - MR) * (VW.hi - VW.lo); }
  function invY(py) { return VW.lo + (PH - MB - py) / (PH - MT - MB) * (VW.hi - VW.lo); }

  /* ---------- small pictures inside the card ---------- */
  function arrowSvg(parent, x1, y1, x2, y2, col, w) {
    var a = Math.atan2(y2 - y1, x2 - x1), h = 7;
    el("line", { x1: x1, y1: y1, x2: x2 - 0.6 * h * Math.cos(a), y2: y2 - 0.6 * h * Math.sin(a), stroke: col, "stroke-width": w || 2.2 }, parent);
    el("path", { d: "M" + x2 + "," + y2 + "L" + (x2 - h * Math.cos(a - 0.4)) + "," + (y2 - h * Math.sin(a - 0.4)) + "L" + (x2 - h * Math.cos(a + 0.4)) + "," + (y2 - h * Math.sin(a + 0.4)) + "Z", fill: col }, parent);
  }
  // w_old + y x = w_new as arrows from the origin (first two weights only)
  function vecPic(wo, yx, wn, ycls) {
    var host = document.createElementNS(NS, "svg"), W = 250, H = 170;
    host.setAttribute("viewBox", "0 0 " + W + " " + H); host.setAttribute("class", "pc-vec");
    var xs = [0, wo[0], wn[0], wo[0] + yx[0]], ys = [0, wo[1], wn[1], wo[1] + yx[1]];
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    var sc = Math.min((W - 70) / Math.max(1, x1 - x0), (H - 40) / Math.max(1, y1 - y0));
    function px(v) { return 35 + (v - x0) * sc + ((W - 70) - (x1 - x0) * sc) / 2; }
    function py(v) { return H - 20 - (v - y0) * sc - ((H - 40) - (y1 - y0) * sc) / 2; }
    el("line", { x1: 4, x2: W - 4, y1: py(0), y2: py(0), stroke: "#d5dae0" }, host); el("line", { x1: px(0), x2: px(0), y1: 4, y2: H - 4, stroke: "#d5dae0" }, host);
    if (wo[0] || wo[1]) arrowSvg(host, px(0), py(0), px(wo[0]), py(wo[1]), MUTED);
    arrowSvg(host, px(wo[0]), py(wo[1]), px(wo[0] + yx[0]), py(wo[1] + yx[1]), ccol(ycls));
    arrowSvg(host, px(0), py(0), px(wn[0]), py(wn[1]), PURPLE, 2.6);
    function lb(x, y, s, c) { var t = txt(x, y, s, { "font-size": 11.5, fill: c, "font-weight": 700, class: "pc-lab", "text-anchor": "middle" }, host); return t; }
    if (wo[0] || wo[1]) lb((px(0) + px(wo[0])) / 2 - 10, (py(0) + py(wo[1])) / 2 - 6, "old w", MUTED);
    lb((px(wo[0]) + px(wo[0] + yx[0])) / 2 + 12, (py(wo[1]) + py(wo[1] + yx[1])) / 2 + 14, (ycls > 0 ? "+x" : "−x"), ccol(ycls));
    lb(px(wn[0]) + (wn[0] >= 0 ? 16 : -16), py(wn[1]) - 6, "new w", PURPLE);
    txt(px(0) - 4, py(0) + 13, "0", { "font-size": 10, fill: MUTED, "text-anchor": "end" }, host);
    return host.outerHTML;
  }

  /* ---------- the steps ---------- */
  function tbl(cols, rows, sumRow) {
    var n = rows.length, sh = rows, cut = false;
    if (n > 12) { sh = rows.slice(0, 8); cut = true; }
    var h = '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>";
    sh.forEach(function (r) { h += "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; });
    if (cut) h += "<tr>" + cols.map(function () { return "<td>⋮</td>"; }).join("") + "</tr>";
    if (sumRow) h += '<tr class="sum">' + sumRow.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>";
    return h + "</table></div>" + (cut ? '<div class="st-hint">Showing 8 of ' + n + " rows.</div>" : "");
  }
  function span(v, k) { return '<span class="' + (v > 1e-12 ? "st-pos" : v < -1e-12 ? "st-neg" : "") + '">' + f(v, k) + "</span>"; }
  function clab(y) { return '<b style="color:' + ccol(y) + '">' + lab(y) + "</b>"; }

  var cache = {};
  function runsFor() {          // training run and margin of the current data, cached per data set
    var key = JSON.stringify(data) + useF;
    if (!cache[key]) {
      var T = train(data, useF), MM = T.status === "converged" && data.length ? maxMargin(data, useF) : null;
      if (Object.keys(cache).length > 20) cache = {};
      cache[key] = { T: T, MM: MM };
    }
    return cache[key];
  }
  var XT = train(XOR, false, 50), XF = train(XOR, true);   // the XOR runs of steps 15-16
  function xorSteps(st) {          // steps 15-16 always use the four XOR corners
    var cyc = XT.ups.slice(0, 4);
    st.push({ phase: "x", title: "XOR: back where it started",
      text: "XOR is $+1$ when exactly one input is 1. Run the perceptron on its four corners: in epoch 1 all four points are mistakes, and the four updates add up to zero, because the two " + clab(1) + " corners minus the two " + clab(-1) + " corners give $(0,1) + (1,0) - (0,0) - (1,1) = (0,0)$ and $1 + 1 - 1 - 1 = 0$. After every epoch the weights are zero again, so epoch 2 repeats epoch 1, for ever. No line can do better: a line would have to meet the four conditions below, one per corner, and they contradict each other: the two " + clab(1) + " conditions add up to $w_1 + w_2 + 2b > 0$, the two " + clab(-1) + " conditions to $w_1 + w_2 + 2b \\le 0$.",
      tex: ["(0,1){:}\\ w_2 + b > 0, \\qquad (1,0){:}\\ w_1 + b > 0", "(0,0){:}\\ b \\le 0, \\qquad (1,1){:}\\ w_1 + w_2 + b \\le 0"],
      html: tbl(["update", "point", "label", "score", "w after", "b after"], cyc.map(function (u, k) { return [k + 1, pt(XOR[u.i]), clab(XOR[u.i][2]), f(u.s), vecT(u.M.w), f(u.M.b)]; })),
      show: { view: "xor", M: cyc[3].M, ft: false, note: "after every epoch: w = (0, 0), b = 0" } });
    var KF = XF.ups.length, EF = XF.eps.length;
    st.push({ phase: "x", title: "A new feature: x₁ · x₂",
      text: "Give the perceptron a third input, the product $x_1 x_2$, which is 1 only at the corner $(1, 1)$. In the space $(x_1, x_2, x_1 x_2)$ the four points are separable by a flat plane, so the convergence theorem applies: after " + KF + " updates in " + EF + " epochs every corner is right. Drawn in the original picture, the boundary $s = 0$ is curved (a hyperbola), because $s$ contains the product term. The perceptron itself is unchanged; only its inputs are new. Choosing such features by hand does not scale; a hidden layer of neurons can learn them from the data, which is the multilayer perceptron of E4.2.",
      tex: ["s = " + lin(XF.M, true), "s(0,0) = " + f(score(XF.M, [0, 0], true)) + ", \\ s(0,1) = " + f(score(XF.M, [0, 1], true)) + ", \\ s(1,0) = " + f(score(XF.M, [1, 0], true)) + ", \\ s(1,1) = " + f(score(XF.M, [1, 1], true))],
      show: { view: "xor", M: XF.M, ft: true } });
    return st;
  }
  var MAXUPD = 6;
  function getSteps() {
    var st = [], n = data.length, isEx = dataKey === "example" && !useF;
    var GM = guessFor(useF), sg = data.map(function (p) { return score(GM, p, useF); }), wg = wrong(data, GM, useF);
    var p0 = data[0];
    // ---------------- 1 · the neuron ----------------
    if (!n) {
      st.push({ phase: "n", title: "Add some points", text: "Tap the picture to add points (choose the label under <i>Your own data</i>). You need points with both labels.", show: { view: "points" } });
    } else {
      st.push({ phase: "n", title: "A neuron that votes",
        text: "A perceptron adds up its inputs with weights, adds a bias and answers with the sign of the total: $+1$ if the score $s$ is positive, $-1$ otherwise. Here the points have two inputs $x_1, x_2$ and a label $y$ that is " + clab(1) + " (blue) or " + clab(-1) + " (red). Our first guess is $w = (-1, 1)$, $b = -1$" + (useF ? " (and weight 0 for $x_1 x_2$)" : "") + ". " +
          (isEx ? "Point 1 at $(2, 4)$ gets $s = 1 > 0$, so the perceptron says $+1$, which is right." : "Point 1 at $" + pt(p0) + "$ gets $s = " + f(sg[0]) + "$."),
        tex: [sTex(GM, p0, false, sg[0]),
          "\\hat y = \\operatorname{sign}(s) = " + (sg[0] > 0 ? "+1" : "-1")],
        html: tbl(["i", "x₁", "x₂", "label y", "score s", "ŷ"], data.map(function (p, i) { return [i + 1, f(p[0], 2), f(p[1], 2), clab(p[2]), span(sg[i]), clab(sg[i] > 0 ? 1 : -1)]; })),
        show: { view: "points", M: GM, ring: 0 } });
      var nw = norm(GM.w);
      st.push({ phase: "n", title: "The line and the arrow w",
        text: "The points with $s = 0$ form a straight line, $" + lin(GM, useF) + " = 0$. The weight vector $\\mathbf w$ (purple arrow) is perpendicular to it and points to the side where $s > 0$, the side the perceptron calls $+1$ (shaded blue). The score is $|\\mathbf w|$ times the signed distance from the line: the farther a point lies on the arrow's side, the larger its score." + (useF ? " With the feature $x_1 x_2$ switched on, the guess still gives it weight 0, so the boundary is still this line." : ""),
        tex: ["\\text{distance of point 1} = \\frac{s}{|\\mathbf w|} = \\frac{" + f(sg[0]) + "}{\\sqrt{" + f(dot(GM.w, GM.w)) + "}} = " + f(sg[0] / nw)],
        show: { view: "points", M: GM, ring: 0, arrow: true } });
      st.push({ phase: "n", title: "Mistakes: y · s ≤ 0",
        text: "A point is classified correctly when its label and its score have the same sign, that is when $y\\,s > 0$. The perceptron counts $y\\,s \\le 0$ as a mistake, <b>including $s = 0$</b>: a point exactly on the line has not been decided. " +
          (wg.length ? "The guess makes " + wg.length + " mistake" + (wg.length > 1 ? "s" : "") + ": point" + (wg.length > 1 ? "s " : " ") + list(wg) + " (black ring)." : "The guess makes no mistake on these points."),
        tex: ["\\text{mistake} \\iff y\\,(\\mathbf w^\\top \\mathbf x + b) \\le 0"],
        html: tbl(["i", "label y", "score s", "y · s", "right?"], data.map(function (p, i) { return [i + 1, clab(p[2]), f(sg[i]), span(p[2] * sg[i]), p[2] * sg[i] > 0 ? "yes" : "<b>no</b>"]; })),
        show: { view: "points", M: GM } });
      // ---------------- 2 · the rule ----------------
      if (wg.length) {
        var k0 = wg[0], pk = data[k0], ck = check(GM, pk, useF), xk = phi(pk, useF), sq = dot(xk, xk) + 1, wn = wrong(data, ck.M, useF);
        var broke = wn.filter(function (i) { return wg.indexOf(i) < 0; });
        st.push({ phase: "r", title: "The learning rule: add y · x",
          text: "Rosenblatt's rule repairs one mistake at a time: for a misclassified point, add $y\\,\\mathbf x$ to the weights and $y$ to the bias. For a " + clab(1) + " point this turns $\\mathbf w$ towards $\\mathbf x$, for a " + clab(-1) + " point away from it. Correct points change nothing. Point " + (k0 + 1) + " at $" + pt(pk) + "$ has label " + clab(pk[2]) + " but score " + f(ck.s) + ", so we add " + (pk[2] > 0 ? "$\\mathbf x$" : "$-\\mathbf x$") + ". The dashed line is the old one.",
          tex: ["\\mathbf w \\leftarrow \\mathbf w + y\\,\\mathbf x = " + vec(GM.w) + " + (" + (pk[2] > 0 ? "+1" : "-1") + ")" + vec(xk, 2) + " = " + vec(ck.M.w), "b \\leftarrow b + y = " + f(GM.b) + " " + (pk[2] > 0 ? "+ 1" : "- 1") + " = " + f(ck.M.b)],
          html: vecPic(GM.w, xk.map(function (v) { return pk[2] * v; }), ck.M.w, pk[2]),
          show: { view: "points", M: ck.M, old: GM, ring: k0, arrow: true } });
        st.push({ phase: "r", title: "Why it helps — and what it can break",
          text: "After the update the same point's $y\\,s$ grows by $|\\mathbf x|^2 + 1$, because $y^2 = 1$: the rule always moves the score in the right direction. Here it jumps from " + f(pk[2] * ck.s) + " to " + f(pk[2] * score(ck.M, pk, useF)) + ". " +
            (broke.length ? "But the rule looks at one point only: the line has moved so far that point" + (broke.length > 1 ? "s " : " ") + list(broke) + (broke.length > 1 ? " are" : " is") + " now wrong. That is why training passes over the data again and again." : "This time no other point became wrong."),
          tex: ["y\\,s_{\\text{new}} = y\\,(\\mathbf w + y\\mathbf x)^\\top \\mathbf x + y\\,(b + y) = y\\,s + |\\mathbf x|^2 + 1", "y\\,s_{\\text{new}} = " + fp(pk[2] * ck.s) + " + " + f(sq - 1, 2) + " + 1 = " + f(pk[2] * ck.s + sq)],
          show: { view: "points", M: ck.M, old: GM, ring: k0 } });
      } else {
        st.push({ phase: "r", title: "The learning rule: add y · x",
          text: "Rosenblatt's rule repairs one mistake at a time: for a misclassified point, add $y\\,\\mathbf x$ to the weights and $y$ to the bias; correct points change nothing. The guess makes no mistake on these points, so the rule would leave it alone. Training from zero (next steps) shows the rule at work.",
          tex: ["\\mathbf w \\leftarrow \\mathbf w + y\\,\\mathbf x, \\qquad b \\leftarrow b + y", "y\\,s_{\\text{new}} = y\\,s + |\\mathbf x|^2 + 1"],
          show: { view: "points", M: GM } });
      }
    }
    // ---------------- 3 · training from zero ----------------
    var hasBoth = data.some(function (p) { return p[2] > 0; }) && data.some(function (p) { return p[2] < 0; });
    if (!n || !hasBoth) {
      st.push({ phase: "t", title: "Training needs both labels", text: "Add points with both labels; with one label only there is nothing to separate.", show: { view: "points" } });
      return xorSteps(st);
    }
    var R = runsFor(), T = R.T, MM = R.MM, K = T.ups.length, E = T.eps.length;
    st.push({ phase: "t", title: "Training starts from zero",
      text: "Start with $\\mathbf w = " + vec(zero(useF).w, 0) + "$ and $b = 0$. Every score is 0, so every point counts as a mistake and there is no line yet. The rule now visits the points in their numbered order, 1 to " + n + "; one pass over all of them is an <b>epoch</b>. Training stops after the first epoch without a mistake. We use learning rate 1, as Rosenblatt did.",
      tex: ["s_i = 0 \\ \\text{for every point} \\;\\Rightarrow\\; y_i\\,s_i = 0 \\le 0"],
      show: { view: "points", M: zero(useF) } });
    var last = -1;
    T.ups.slice(0, MAXUPD).forEach(function (u, k) {
      var p = data[u.i], x = phi(p, useF), skipped = [], w2 = wrong(data, u.M, useF), wasW = wrong(data, u.old, useF);
      // points checked since the previous update (they were right)
      var prevEp = k ? T.ups[k - 1].ep : 1, prevI = k ? T.ups[k - 1].i : -1;
      if (u.ep === prevEp) { for (var j = prevI + 1; j < u.i; j++) skipped.push(j); }
      else { for (var j2 = prevI + 1; j2 < n; j2++) skipped.push(j2); for (var j3 = 0; j3 < u.i; j3++) skipped.push(j3); }
      var broke = w2.filter(function (i) { return wasW.indexOf(i) < 0; }), fixed = w2.indexOf(u.i) < 0, same = -1;
      for (var q = 0; q < k; q++) { var Mq = T.ups[q].M, A1 = aug(Mq), A2 = aug(u.M), r = norm(A2) / norm(A1), ok = true; for (var z = 0; z < A1.length; z++) if (Math.abs(A2[z] - r * A1[z]) > 1e-9) ok = false; if (ok) { same = q; break; } }
      st.push({ phase: "t", title: "Update " + (k + 1) + ": epoch " + u.ep + ", point " + (u.i + 1),
        text: (skipped.length ? "Point" + (skipped.length > 1 ? "s " : " ") + list(skipped) + (skipped.length > 1 ? " were" : " was") + " right and changed nothing" + (u.ep !== prevEp && k ? " (a new epoch began after point " + n + ")" : "") + ". " : "") +
          "Point " + (u.i + 1) + " at $" + pt(p) + "$ has label " + clab(p[2]) + " and score " + f(u.s) + (u.s === 0 ? " — it lies on the line, which counts as a mistake" : ", the wrong sign") + ". So " + (p[2] > 0 ? "add $\\mathbf x$ to $\\mathbf w$ and 1 to $b$" : "subtract $\\mathbf x$ from $\\mathbf w$ and 1 from $b$") + ". " +
          (fixed ? "The point is now right" : "The point is still wrong, but its $y\\,s$ grew by $|\\mathbf x|^2 + 1$") + (broke.length ? "; point" + (broke.length > 1 ? "s " : " ") + list(broke) + (broke.length > 1 ? " became" : " became") + " wrong" : "") + ". " +
          (w2.length ? w2.length + " of " + n + " points are wrong now." : "<b>All " + n + " points are right now.</b>") +
          (same >= 0 ? " The line is back where it was after update " + (same + 1) + ": the new weights and bias point in the same direction as they did then." : ""),
        tex: [sTex(u.old, p, useF, u.s),
          "\\mathbf w \\leftarrow " + vec(u.old.w) + (p[2] > 0 ? " + " : " - ") + vec(x, 2) + " = " + vec(u.M.w) + ", \\quad b \\leftarrow " + f(u.old.b) + (p[2] > 0 ? " + 1" : " - 1") + " = " + f(u.M.b)],
        html: vecPic(u.old.w.slice(0, 2), x.slice(0, 2).map(function (v) { return p[2] * v; }), u.M.w.slice(0, 2), p[2]),
        show: { view: "points", M: u.M, old: isZero(u.old) ? null : u.old, ring: u.i, arrow: !useF } });
      last = k;
    });
    var epRows = T.eps.map(function (m, e) { return [e + 1, m]; });
    if (T.status === "converged") {
      st.push({ phase: "t", title: "No mistakes left",
        text: (K > MAXUPD ? "The next " + (K - MAXUPD) + " updates work the same way. " : "") + "Epoch " + E + " goes through all " + n + " points without a mistake, so training stops: <b>" + K + " update" + (K > 1 ? "s" : "") + " in " + E + " epoch" + (E > 1 ? "s" : "") + "</b>. The final " + (useF ? "boundary" : "line") + " separates the two labels" + (useF ? "" : ", but notice how close it passes to some points: the perceptron stops at the first line that works, not at the safest one (support vector machines, E2.3, look for the widest gap)") + ".",
        tex: ["\\mathbf w = " + vec(T.M.w) + ", \\quad b = " + f(T.M.b), "\\text{boundary: } " + lin(T.M, useF) + " = 0"],
        html: tbl(["epoch", "mistakes"], epRows),
        show: { view: "points", M: T.M, arrow: !useF } });
    } else {
      st.push({ phase: "t", title: T.status === "cycle" ? "It never stops" : "Still making mistakes",
        text: (T.status === "cycle" ? "At the end of epoch " + T.rep.to + " the weights are exactly what they were " + (T.rep.from ? "at the end of epoch " + T.rep.from : "at the start") + ". From here every epoch repeats an earlier one, so the mistakes never stop: " : "After " + E + " epochs the perceptron still makes mistakes in every epoch: ") +
          "no straight " + (useF ? "boundary of this form" : "line") + " separates these points, and the rule keeps pulling the line back and forth. The last epoch made " + T.eps[E - 1] + " mistakes.",
        tex: ["\\mathbf w = " + vec(T.M.w) + ", \\quad b = " + f(T.M.b) + " \\ \\text{(after epoch " + E + ")}"],
        html: tbl(["epoch", "mistakes"], epRows),
        show: { view: "points", M: T.M, arrow: !useF } });
    }
    // ---------------- 4 · convergence ----------------
    if (T.status === "converged" && MM) {
      var Kb = Math.floor(MM.bound + 1e-9), uM = { w: MM.u.slice(0, -1), b: MM.u[MM.u.length - 1] }, xs = phi(data[MM.sv[0]], useF);
      st.push({ phase: "c", title: "Why it must stop: the convergence theorem",
        text: "Write each point with a 1 appended, $\\tilde{\\mathbf x} = (\\mathbf x, 1)$, and the weights with the bias appended, $\\tilde{\\mathbf w} = (\\mathbf w, b)$. Let $R$ be the length of the longest $\\tilde{\\mathbf x}$, and suppose some unit vector $\\mathbf u$ separates the points with room to spare: $y\\,\\mathbf u^\\top \\tilde{\\mathbf x} \\ge \\gamma > 0$ for every point. Then the perceptron makes <b>at most $(R/\\gamma)^2$ mistakes</b>, whatever the order. The purple dashed line is the $\\mathbf u$ with the largest $\\gamma$ (dotted: where $\\mathbf u^\\top\\tilde{\\mathbf x} = \\pm\\gamma$). Here the theorem promises at most " + Kb + " mistakes; the perceptron needed " + K + ".",
        tex: ["R = \\max_i |\\tilde{\\mathbf x}_i| = " + f(MM.R), "\\gamma = \\min_i y_i\\,\\mathbf u^\\top \\tilde{\\mathbf x}_i = " + f(MM.gamma), "\\Big(\\frac{R}{\\gamma}\\Big)^2 = \\Big(\\frac{" + f(MM.R) + "}{" + f(MM.gamma) + "}\\Big)^2 = " + f(MM.bound, 2) + " \\;\\ge\\; " + K],
        html: '<div class="st-hint">u = ' + vecT(MM.u) + " (weights, then bias). The points closest to its line, at y·uᵀx̃ = γ: " + list(MM.sv.filter(function (i) { return Math.abs(data[i][2] * dot(MM.u, phi(data[i], useF).concat([1])) - MM.gamma) < 1e-6; })) + ".</div>",
        show: { view: "points", M: T.M, margin: { M: uM, g: MM.gamma } } });
      var rows = [], ws = [zero(useF)].concat(T.ups.map(function (u) { return u.M; }));
      ws.forEach(function (M, k) { rows.push([k, f(dot(MM.u, aug(M))), f(k * MM.gamma), f(norm(aug(M))), f(Math.sqrt(k) * MM.R)]); });
      st.push({ phase: "c", title: "The proof in two inequalities",
        text: "Follow $\\tilde{\\mathbf w}_k$, the weights after $k$ mistakes. Each mistake adds $y\\tilde{\\mathbf x}$. <b>(1)</b> Its component along $\\mathbf u$ grows by at least $\\gamma$, so $\\mathbf u^\\top\\tilde{\\mathbf w}_k \\ge k\\gamma$: linear growth. <b>(2)</b> Its squared length grows by at most $R^2$, because the cross term $2y\\,\\tilde{\\mathbf w}^\\top\\tilde{\\mathbf x}$ is $\\le 0$ for a mistake; so $|\\tilde{\\mathbf w}_k| \\le \\sqrt{k}\\,R$: square-root growth. A component can never exceed the length, so $k\\gamma \\le \\sqrt k R$, which gives $k \\le (R/\\gamma)^2$. The chart shows both quantities for this run (dots) between their bounds (dashed); the bounds meet at $k = " + f(MM.bound, 1) + "$.",
        tex: ["\\mathbf u^\\top \\tilde{\\mathbf w}_{k+1} = \\mathbf u^\\top \\tilde{\\mathbf w}_k + y\\,\\mathbf u^\\top\\tilde{\\mathbf x} \\ge \\mathbf u^\\top \\tilde{\\mathbf w}_k + \\gamma",
          "|\\tilde{\\mathbf w}_{k+1}|^2 = |\\tilde{\\mathbf w}_k|^2 + 2y\\,\\tilde{\\mathbf w}_k^\\top\\tilde{\\mathbf x} + |\\tilde{\\mathbf x}|^2 \\le |\\tilde{\\mathbf w}_k|^2 + R^2",
          "k\\gamma \\le \\mathbf u^\\top \\tilde{\\mathbf w}_k \\le |\\tilde{\\mathbf w}_k| \\le \\sqrt{k}\\,R \\;\\Rightarrow\\; k \\le \\Big(\\frac{R}{\\gamma}\\Big)^2"],
        html: tbl(["k", "uᵀw̃ₖ", "kγ", "|w̃ₖ|", "√k R"], rows),
        show: { view: "proof" } });
    } else {
      st.push({ phase: "c", title: "No margin, no guarantee",
        text: "The convergence theorem needs a separating line with a margin $\\gamma > 0$. " + (T.status === "cycle" ? "These points have none: the run repeats itself, so it can never end. " : "No separating line was found in " + MAXEP + " epochs, and the mistakes per epoch (chart) do not fall to zero. ") + "On data that no line separates, the perceptron's weights never settle; the line it ends with depends on where you stop. Logistic regression (E1.6) does not have this problem: it minimises a smooth loss that has a best value even when the classes overlap.",
        tex: ["\\nexists\\, \\mathbf u: \\ y_i\\,\\mathbf u^\\top\\tilde{\\mathbf x}_i > 0 \\ \\text{for all } i"],
        show: { view: "epochs" } });
    }
    return xorSteps(st);
  }

  /* ---------- drawing: points, regions and lines ---------- */
  var regCache = {};
  function regionURL(M, ft, V) {
    var key = JSON.stringify(M) + ft + V.lo + V.hi;
    if (regCache[key]) return regCache[key];
    var N = 140, cv = document.createElement("canvas"); cv.width = N; cv.height = N;
    var ctx = cv.getContext("2d"), img = ctx.createImageData(N, N), sgn = new Int8Array(N * N), i, j, z = isZero(M);
    for (j = 0; j < N; j++) for (i = 0; i < N; i++) {
      var x = V.lo + (i + 0.5) / N * (V.hi - V.lo), y = V.hi - (j + 0.5) / N * (V.hi - V.lo);
      sgn[j * N + i] = z ? 0 : score(M, [x, y], ft) > 0 ? 1 : -1;
    }
    for (j = 0; j < N; j++) for (i = 0; i < N; i++) {
      var k = j * N + i, s = sgn[k], c = s === 0 ? [238, 240, 243] : LIGHT[s];
      var edge = s !== 0 && ((i + 1 < N && sgn[k + 1] !== s) || (j + 1 < N && sgn[k + N] !== s));
      var m = edge && ft ? 0.45 : 1;
      img.data[4 * k] = c[0] * m; img.data[4 * k + 1] = c[1] * m; img.data[4 * k + 2] = c[2] * m; img.data[4 * k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    var url = cv.toDataURL(), keys = Object.keys(regCache); if (keys.length > 40) delete regCache[keys[0]];
    regCache[key] = url; return url;
  }
  function lineEnds(M, V) {    // the line w1 x1 + w2 x2 + b = 0 across the view
    var w1 = M.w[0], w2 = M.w[1], b0 = M.b;
    if (Math.abs(w2) > 1e-12) return [[V.lo, -(b0 + w1 * V.lo) / w2], [V.hi, -(b0 + w1 * V.hi) / w2]];
    if (Math.abs(w1) > 1e-12) return [[-b0 / w1, V.lo], [-b0 / w1, V.hi]];
    return null;
  }
  function drawLine(M, at) { var e = lineEnds(M, VW); if (e) el("line", Object.assign({ x1: X(e[0][0]), y1: Y(e[0][1]), x2: X(e[1][0]), y2: Y(e[1][1]), "clip-path": "url(#pc-clip)" }, at)); }
  function drawPoints() {
    var xorView = show.view === "xor", d = xorView ? XOR : data, ft = xorView ? !!show.ft : useF;
    VW = xorView ? VX : PRESETS[dataKey].view;
    var M = show.M || cur;
    var defs = el("defs", {}), cp = el("clipPath", { id: "pc-clip" }, defs); el("rect", { x: X(VW.lo), y: Y(VW.hi), width: X(VW.hi) - X(VW.lo), height: Y(VW.lo) - Y(VW.hi) }, cp);
    el("image", { href: regionURL(M, ft, VW), x: X(VW.lo), y: Y(VW.hi), width: X(VW.hi) - X(VW.lo), height: Y(VW.lo) - Y(VW.hi), preserveAspectRatio: "none" });
    for (var t = VW.lo; t <= VW.hi + 1e-9; t += VW.tick) {
      el("line", { x1: X(t), x2: X(t), y1: Y(VW.lo), y2: Y(VW.hi), stroke: "rgba(255,255,255,.6)" }); el("line", { x1: X(VW.lo), x2: X(VW.hi), y1: Y(t), y2: Y(t), stroke: "rgba(255,255,255,.6)" });
      txt(X(t), PH - MB + 15, f(t, 1), { "text-anchor": "middle", "font-size": 11, fill: MUTED }); txt(ML - 6, Y(t) + 4, f(t, 1), { "text-anchor": "end", "font-size": 11, fill: MUTED });
    }
    if (VW.lo < 0) { el("line", { x1: X(0), x2: X(0), y1: Y(VW.lo), y2: Y(VW.hi), stroke: "#9aa5b1", "stroke-width": 0.8 }); el("line", { x1: X(VW.lo), x2: X(VW.hi), y1: Y(0), y2: Y(0), stroke: "#9aa5b1", "stroke-width": 0.8 }); }
    el("rect", { x: X(VW.lo), y: Y(VW.hi), width: X(VW.hi) - X(VW.lo), height: Y(VW.lo) - Y(VW.hi), fill: "none", stroke: "#9aa5b1" });
    txt((ML + PW - MR) / 2, PH - 6, "x₁", { "text-anchor": "middle", "font-size": 13, fill: INK });
    txt(14, (MT + PH - MB) / 2, "x₂", { "text-anchor": "middle", "font-size": 13, fill: INK });
    if (show.lines) show.lines.forEach(function (L, k) { if (!isZero(L)) drawLine(L, { stroke: MUTED, "stroke-width": 1.4, "stroke-dasharray": "2 3", opacity: 0.8 }); });
    if (show.margin) {
      var mg = show.margin, nw = norm(mg.M.w);
      [-1, 1].forEach(function (sg) { drawLine({ w: mg.M.w, b: mg.M.b - sg * mg.g }, { stroke: PURPLE, "stroke-width": 1, "stroke-dasharray": "1.5 3" }); });
      drawLine(mg.M, { stroke: PURPLE, "stroke-width": 2, "stroke-dasharray": "7 4" });
    }
    if (show.old && !ft && !isZero(show.old)) drawLine(show.old, { stroke: INK, "stroke-width": 1.5, "stroke-dasharray": "6 4", opacity: 0.55 });
    if (!ft && !isZero(M)) drawLine(M, { stroke: INK, "stroke-width": 2.2 });
    if (show.arrow && !ft && !isZero(M) && (M.w[0] || M.w[1])) {   // w, drawn from the point of the line nearest the centre
      var c = [(VW.lo + VW.hi) / 2, (VW.lo + VW.hi) / 2], ww = M.w[0] * M.w[0] + M.w[1] * M.w[1], s0 = (M.w[0] * c[0] + M.w[1] * c[1] + M.b) / ww;
      var fc = [c[0] - s0 * M.w[0], c[1] - s0 * M.w[1]], L = 0.16 * (VW.hi - VW.lo) / Math.sqrt(ww), dir = [-M.w[1] / Math.sqrt(ww), M.w[0] / Math.sqrt(ww)];
      var f0 = null, best = -1, span2 = VW.hi - VW.lo, pad = 0.06 * span2;
      for (var tt = -0.45; tt <= 0.4501; tt += 0.05) {     // candidate feet along the line; keep the one farthest from the points
        var cf = [fc[0] + tt * span2 * dir[0], fc[1] + tt * span2 * dir[1]], ct = [cf[0] + L * M.w[0], cf[1] + L * M.w[1]];
        if (Math.min(cf[0], ct[0]) < VW.lo + pad || Math.max(cf[0], ct[0]) > VW.hi - pad || Math.min(cf[1], ct[1]) < VW.lo + pad || Math.max(cf[1], ct[1]) > VW.hi - pad) continue;
        var md = Infinity; d.forEach(function (p) { [0, 0.5, 1].forEach(function (q) { var qx = cf[0] + q * (ct[0] - cf[0]), qy = cf[1] + q * (ct[1] - cf[1]); md = Math.min(md, Math.hypot(p[0] - qx, p[1] - qy)); }); });
        md -= 0.02 * Math.abs(tt) * span2;            // prefer the centre when distances are similar
        if (md > best) { best = md; f0 = cf; }
      }
      var tip = f0 ? [f0[0] + L * M.w[0], f0[1] + L * M.w[1]] : null;
      if (f0) {
        arrowSvg(svg, X(f0[0]), Y(f0[1]), X(tip[0]), Y(tip[1]), PURPLE, 2.6);
        txt(X(tip[0]) + 8, Y(tip[1]) - 4, "w", { "font-size": 14, "font-style": "italic", "font-weight": 700, fill: PURPLE, class: "pc-lab" });
      }
    }
    var big = d.length > 20;
    d.forEach(function (p, i) {
      var bad = p[2] * score(M, p, ft) <= 0, cx = X(p[0]), cy = Y(p[1]), r = big ? 5.5 : 9;
      el("circle", { cx: cx, cy: cy, r: r, fill: ccol(p[2]), stroke: bad ? "#111" : "#fff", "stroke-width": bad ? 2.6 : 1.8 });
      if (!big) txt(cx, cy + 4.2, p[2] > 0 ? "+" : "−", { "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: "#fff" });
      if (d.length <= 12) txt(cx + 11, cy - 9, xorView ? pt(p) : i + 1, { "font-size": xorView ? 11 : 10.5, fill: INK, class: "pc-lab" });
    });
    if (show.note) txt((X(VW.lo) + X(VW.hi)) / 2, Y(VW.hi) + 20, show.note, { "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: PURPLE, class: "pc-lab" });
    if (show.ring != null && d[show.ring]) el("circle", { cx: X(d[show.ring][0]), cy: Y(d[show.ring][1]), r: big ? 10 : 15, fill: "none", stroke: PURPLE, "stroke-width": 2.6 });
  }

  /* ---------- drawing: the two quantities of the proof, or mistakes per epoch ---------- */
  function drawProof() {
    var R = runsFor(), T = R.T, MM = R.MM, K = T.ups.length, B = MM.bound, kmax = Math.max(K + 1, Math.ceil(B * 1.08));
    var ws = [zero(useF)].concat(T.ups.map(function (u) { return u.M; })), a = ws.map(function (M) { return dot(MM.u, aug(M)); }), nn = ws.map(function (M) { return norm(aug(M)); });
    var ymax = Math.max(Math.sqrt(kmax) * MM.R, Math.max.apply(null, nn)) * 1.05;
    var l = 50, r = PW - 14, tp = 40, bt = PH - 50;
    function px(k) { return l + k / kmax * (r - l); } function py(v) { return bt - v / ymax * (bt - tp); }
    txt(PW / 2, 22, "After k mistakes: two quantities and their bounds", { "text-anchor": "middle", "font-size": 13.5, "font-weight": 700, fill: INK });
    el("rect", { x: l, y: tp, width: r - l, height: bt - tp, fill: "#fcfcfd", stroke: "#cbd2d9" });
    var d1 = "", d2 = "";
    for (var i = 0; i <= 200; i++) { var k = i / 200 * kmax; d1 += (i ? "L" : "M") + px(k).toFixed(1) + "," + py(Math.sqrt(k) * MM.R).toFixed(1); d2 += (i ? "L" : "M") + px(k).toFixed(1) + "," + py(k * MM.gamma).toFixed(1); }
    el("path", { d: d1, fill: "none", stroke: AMBER, "stroke-width": 1.6, "stroke-dasharray": "6 4" });
    el("path", { d: d2, fill: "none", stroke: GREEN, "stroke-width": 1.6, "stroke-dasharray": "6 4" });
    el("line", { x1: px(B), x2: px(B), y1: tp, y2: bt, stroke: PURPLE, "stroke-dasharray": "3 3" });
    txt(px(B) - 4, tp + 14, "bounds meet: k = " + f(B, 1), { "text-anchor": "end", "font-size": 11, fill: PURPLE, "font-weight": 700 });
    var p1 = "", p2 = "";
    ws.forEach(function (M, k) { p1 += (k ? "L" : "M") + px(k) + "," + py(nn[k]); p2 += (k ? "L" : "M") + px(k) + "," + py(a[k]); });
    el("path", { d: p1, fill: "none", stroke: AMBER, "stroke-width": 2 }); el("path", { d: p2, fill: "none", stroke: GREEN, "stroke-width": 2 });
    ws.forEach(function (M, k) { el("circle", { cx: px(k), cy: py(nn[k]), r: 3.5, fill: AMBER }); el("circle", { cx: px(k), cy: py(a[k]), r: 3.5, fill: GREEN }); });
    el("line", { x1: px(K), x2: px(K), y1: bt, y2: bt + 6, stroke: INK });
    txt(px(K), bt + 17, "stopped: k = " + K, { "text-anchor": px(K) < l + 40 ? "start" : "middle", "font-size": 10.5, fill: INK });
    txt(r, bt + 17, kmax, { "text-anchor": "end", "font-size": 10, fill: MUTED }); txt(l, bt + 17, "0", { "text-anchor": "middle", "font-size": 10, fill: MUTED });
    txt((l + r) / 2, PH - 12, "number of mistakes k", { "text-anchor": "middle", "font-size": 12, fill: INK });
    txt(l - 6, py(ymax / 1.05) + 4, f(ymax / 1.05, 1), { "text-anchor": "end", "font-size": 10, fill: MUTED });
    var xL = px(kmax * 0.42);
    txt(xL, py(Math.sqrt(kmax * 0.42) * MM.R) - 8, "√k R (upper bound)", { "font-size": 11, fill: AMBER, "font-weight": 700, class: "pc-lab" });
    txt(px(kmax * 0.6), py(kmax * 0.6 * MM.gamma) + 16, "kγ (lower bound)", { "font-size": 11, fill: GREEN, "font-weight": 700, class: "pc-lab" });
  }
  function drawEpochs() {
    var T = runsFor().T, E = T.eps.length, show2 = T.eps.slice(0, 60), mx = Math.max(1, Math.max.apply(null, show2));
    var l = 46, r = PW - 14, tp = 44, bt = PH - 50, bw = (r - l) / show2.length;
    txt(PW / 2, 22, "Mistakes in each epoch" + (E > 60 ? " (first 60 of " + E + ")" : ""), { "text-anchor": "middle", "font-size": 13.5, "font-weight": 700, fill: INK });
    el("rect", { x: l, y: tp, width: r - l, height: bt - tp, fill: "#fcfcfd", stroke: "#cbd2d9" });
    show2.forEach(function (m, e) { var h = m / mx * (bt - tp); el("rect", { x: l + e * bw + bw * 0.12, y: bt - h, width: bw * 0.76, height: Math.max(0.5, h), fill: RED, opacity: 0.8 }); });
    txt(l - 6, tp + 4, mx, { "text-anchor": "end", "font-size": 10, fill: MUTED }); txt(l - 6, bt + 4, "0", { "text-anchor": "end", "font-size": 10, fill: MUTED });
    txt((l + r) / 2, PH - 12, "epoch", { "text-anchor": "middle", "font-size": 12, fill: INK });
    txt(l, bt + 16, "1", { "text-anchor": "start", "font-size": 10, fill: MUTED }); txt(r, bt + 16, show2.length, { "text-anchor": "end", "font-size": 10, fill: MUTED });
  }
  function drawPlot() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var lg = app.querySelector("#pc-legend"), sw = function (c, s, extra) { return '<span><i class="sq" style="background:' + c + (extra || "") + '"></i>' + s + "</span>"; };
    if (show.view === "proof") { drawProof(); lg.innerHTML = '<span><i style="background:' + GREEN + '"></i>uᵀw̃ₖ (dashed: kγ)</span><span><i style="background:' + AMBER + '"></i>|w̃ₖ| (dashed: √k R)</span>'; return; }
    if (show.view === "epochs") { drawEpochs(); lg.innerHTML = sw(RED, "mistakes in the epoch"); return; }
    drawPoints();
    lg.innerHTML = sw(BLUE, "label +1") + sw(RED, "label −1") + sw("#fff", "mistake (y·s ≤ 0)", ";border:2px solid #111") +
      ((show.view === "xor" ? !show.ft : !useF) && !isZero(show.M || cur) ? '<span><i style="background:' + INK + '"></i>s = 0</span>' : "") +
      (show.old ? '<span><i style="background:repeating-linear-gradient(90deg,' + INK + ' 0 5px,transparent 5px 8px);opacity:.6"></i>before the update</span>' : "") +
      (show.margin ? '<span><i style="background:' + PURPLE + '"></i>best separator u</span>' : "") +
      (show.view !== "xor" && app.querySelector("#pc-add").checked ? '<span class="st-hint">Tap the picture to add a point.</span>' : "");
  }

  /* ---------- the "Train it yourself" panel ---------- */
  var cur = zero(useF), pos = 0, ep = 1, epM = 0, epochs = [], lastChk = null, done = false, nChecks = 0;
  function resetTrain() { cur = zero(useF); pos = 0; ep = 1; epM = 0; epochs = []; lastChk = null; done = false; nChecks = 0; }
  function checkOne() {
    if (!data.length || done) return;
    var c = check(cur, data[pos], useF);
    lastChk = { i: pos, mistake: c.mistake, old: cur, s: c.s };
    if (c.mistake) { cur = c.M; epM++; }
    pos++; nChecks++;
    if (pos >= data.length) { epochs.push(epM); if (!epM) done = true; epM = 0; pos = 0; ep++; }
  }
  function drawTrain() {
    var n = data.length, s = "";
    if (n) {
      var w = wrong(data, cur, useF).length;
      s = "Weights <b>w = " + vecT(cur.w) + "</b>, <b>b = " + f(cur.b) + "</b> &nbsp;·&nbsp; " + (n - w) + " of " + n + " points right";
      if (lastChk) s += "<br>Last check: point " + (lastChk.i + 1) + ", score " + f(lastChk.s) + (lastChk.mistake ? " → <b>mistake, updated</b>" : " → right, no change");
      s += "<br>" + (done ? "<b>Stopped:</b> epoch " + epochs.length + " made no mistake." : "Epoch " + ep + ", next point " + (pos + 1) + "; mistakes so far in this epoch: " + epM + ".");
      if (!done && epochs.length >= MAXEP) s += " No separating line after " + MAXEP + " epochs.";
    }
    app.querySelector("#pc-tstat").innerHTML = s;
    var c = app.querySelector("#pc-curve"); while (c.firstChild) c.removeChild(c.firstChild);
    var W = 340, H = 150, ml = 30, mb = 22, mt = 10, mr = 8;
    el("rect", { x: ml, y: mt, width: W - ml - mr, height: H - mt - mb, fill: "#fcfcfd", stroke: "#cbd2d9" }, c);
    txt(W / 2, H - 4, "epoch", { "text-anchor": "middle", "font-size": 10.5, fill: INK }, c);
    txt(10, (mt + H - mb) / 2, "mistakes", { "text-anchor": "middle", "font-size": 10.5, fill: INK, transform: "rotate(-90 10 " + (mt + H - mb) / 2 + ")" }, c);
    if (!epochs.length) { txt(W / 2, H / 2, "Finish an epoch to see its mistakes", { "text-anchor": "middle", "font-size": 11, fill: MUTED }, c); return; }
    var sh = epochs.slice(-60), off = epochs.length - sh.length, mx = Math.max(1, Math.max.apply(null, sh)), bw = (W - ml - mr) / Math.max(sh.length, 5);
    sh.forEach(function (m, e) { var h = m / mx * (H - mt - mb); el("rect", { x: ml + e * bw + bw * 0.12, y: H - mb - h, width: bw * 0.76, height: Math.max(0.5, h), fill: m ? RED : GREEN, opacity: 0.8 }, c); if (!m) txt(ml + e * bw + bw / 2, H - mb - 4, "0", { "text-anchor": "middle", "font-size": 10, fill: GREEN }, c); });
    txt(ml - 4, mt + 8, mx, { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, c);
    txt(ml, H - mb + 12, off + 1, { "font-size": 9.5, fill: MUTED }, c); txt(ml + sh.length * bw, H - mb + 12, epochs.length, { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, c);
  }
  function trained() {
    show = { view: "points", M: null, ring: lastChk ? lastChk.i : null, old: lastChk && lastChk.mistake ? lastChk.old : null, arrow: !useF };
    drawTrain(); drawPlot();
  }
  app.querySelector("#pc-one").addEventListener("click", function () { checkOne(); trained(); });
  app.querySelector("#pc-ep").addEventListener("click", function () { if (done) return; var e0 = epochs.length; while (!done && epochs.length === e0 && data.length) checkOne(); trained(); });
  app.querySelector("#pc-all").addEventListener("click", function () { var lim = nChecks + MAXEP * Math.max(1, data.length); while (!done && data.length && nChecks < lim && epochs.length < MAXEP) checkOne(); trained(); });
  app.querySelector("#pc-zero").addEventListener("click", function () { resetTrain(); trained(); });
  app.querySelector("#pc-feat").addEventListener("change", function () { useF = this.checked; changedData(); });

  /* ---------- events ---------- */
  function changedData() { resetTrain(); stepper.refresh(); drawTrain(); }
  function svgPt(ev) { var r = svg.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width * PW, (ev.clientY - r.top) / r.height * PH]; }
  svg.addEventListener("pointerdown", function (ev) {
    if (!app.querySelector("#pc-add").checked || (show.view && show.view !== "points")) return;
    ev.preventDefault();
    var p = svgPt(ev); if (p[0] < X(VW.lo) || p[0] > X(VW.hi) || p[1] < Y(VW.hi) || p[1] > Y(VW.lo)) return;
    undo.push(JSON.stringify(data));
    data.push([r1(invX(p[0])), r1(invY(p[1])), parseInt(app.querySelector("#pc-cls").value, 10)]);
    changedData();
  });
  sel.addEventListener("change", function () { loadPreset(sel.value); });
  app.querySelector("#pc-add").addEventListener("change", drawPlot);
  app.querySelector("#pc-undo").addEventListener("click", function () { if (undo.length) { data = JSON.parse(undo.pop()); changedData(); } });
  app.querySelector("#pc-reset").addEventListener("click", function () { loadPreset(dataKey); });
  function loadPreset(k) { dataKey = k; sel.value = k; undo = []; data = PRESETS[k].make(); VW = PRESETS[k].view; changedData(); }

  var show = {};
  var stepper = Stepper({
    bar: app.querySelector("#pc-bar"), card: card,
    phases: [{ key: "n", label: "1 · Neuron" }, { key: "r", label: "2 · Rule" }, { key: "t", label: "3 · Training" }, { key: "c", label: "4 · Convergence" }, { key: "x", label: "5 · XOR" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; drawPlot(); },
    playMs: 4200,
  });
  window.addEventListener("hashchange", function () {
    var h = U.readHash(), ch = false;
    if (h.data && PRESETS[h.data] && h.data !== dataKey) { dataKey = h.data; sel.value = dataKey; data = PRESETS[dataKey].make(); VW = PRESETS[dataKey].view; ch = true; }
    if (h.feat != null && (h.feat === "1") !== useF) { useF = h.feat === "1"; app.querySelector("#pc-feat").checked = useF; ch = true; }
    if (ch) changedData();
  });
  drawTrain();
  window.PerceptronApi = { train: train, maxMargin: maxMargin, check: check, score: score, wrong: wrong,
    getData: function () { return data; }, setData: function (d) { data = d; changedData(); }, steps: function () { return getSteps(); }, stepper: function () { return stepper; }, useF: function () { return useF; } };
}
