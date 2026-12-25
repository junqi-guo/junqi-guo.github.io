/* Principal component analysis, step by step. Part 1: five points by hand: centring, the variance of the projections onto a
 * direction u at any angle, and the covariance matrix with Var = u'Su. Part 2: the derivation: maximise u'Su with |u| = 1 by a
 * Lagrange multiplier, so Su = lambda u; the 2x2 eigenproblem solved by hand (4.5 and 0.5); the second component and the total
 * variance. Part 3: scores, reconstruction, error = discarded variance (Pythagoras), and the SVD. Part 4: the 64-pixel digits
 * (explained variance, reconstructions from k components), units and standardising. "Try it yourself": add points, turn u.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_pcastep.py repeats every number and compares with NumPy and scikit-learn's PCA.
 * URL hash: #step=N.
 */
function PcaStepDemo() {
  "use strict";
  var app = document.getElementById("app");

  /* ---------- random numbers ---------- */
  /* (none needed: the five points are fixed and the digits come from pca-digits.json) */

  /* ---------- linear algebra for two dimensions ---------- */
  var P5 = [[1, 2], [2, 1], [3, 4], [4, 3], [5, 5]];
  function meanOf(X) { var m = [0, 0]; X.forEach(function (x) { m[0] += x[0]; m[1] += x[1]; }); return [m[0] / X.length, m[1] / X.length]; }
  function centre(X) { var m = meanOf(X); return X.map(function (x) { return [x[0] - m[0], x[1] - m[1]]; }); }
  function cov(X) {
    var C = centre(X), n = X.length, a = 0, b = 0, c = 0;
    C.forEach(function (x) { a += x[0] * x[0]; b += x[0] * x[1]; c += x[1] * x[1]; });
    return [[a / (n - 1), b / (n - 1)], [b / (n - 1), c / (n - 1)]];
  }
  function eig2(S) {                                   // symmetric 2x2: eigenvalues (descending) and unit eigenvectors
    var a = S[0][0], b = S[0][1], c = S[1][1], m = (a + c) / 2, r = Math.sqrt((a - c) * (a - c) / 4 + b * b);
    var l1 = m + r, l2 = m - r, v1;
    if (Math.abs(b) > 1e-14) v1 = [b, l1 - a]; else v1 = a >= c ? [1, 0] : [0, 1];
    var nv = Math.hypot(v1[0], v1[1]); v1 = [v1[0] / nv, v1[1] / nv];
    if (v1[0] < 0 || (v1[0] === 0 && v1[1] < 0)) v1 = [-v1[0], -v1[1]];
    return { l: [l1, l2], v: [v1, [-v1[1], v1[0]]] };
  }
  function unit(deg) { var t = deg * Math.PI / 180; return [Math.cos(t), Math.sin(t)]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1]; }
  function varAlong(X, u) { var C = centre(X), s = 0; C.forEach(function (x) { var z = dot(x, u); s += z * z; }); return s / (X.length - 1); }
  function quad(S, u) { return u[0] * u[0] * S[0][0] + 2 * u[0] * u[1] * S[0][1] + u[1] * u[1] * S[1][1]; }
  var S5 = cov(P5), E5 = eig2(S5), M5 = meanOf(P5), C5 = centre(P5);
  var Z1 = C5.map(function (x) { return dot(x, E5.v[0]); }), Z2 = C5.map(function (x) { return dot(x, E5.v[1]); });
  var R5 = P5.map(function (x, i) { return [M5[0] + Z1[i] * E5.v[0][0], M5[1] + Z1[i] * E5.v[0][1]]; });
  var ERR = Z2.reduce(function (s, z) { return s + z * z; }, 0);
  function scaled(X, sx) { return X.map(function (x) { return [x[0] * sx, x[1]]; }); }
  function standardised(X) {
    var m = meanOf(X), s = [0, 0];
    X.forEach(function (x) { s[0] += (x[0] - m[0]) * (x[0] - m[0]); s[1] += (x[1] - m[1]) * (x[1] - m[1]); });
    s = [Math.sqrt(s[0] / (X.length - 1)), Math.sqrt(s[1] / (X.length - 1))];
    return X.map(function (x) { return [(x[0] - m[0]) / s[0], (x[1] - m[1]) / s[1]]; });
  }

  /* ---------- the digits (derived file) ---------- */
  var DG = null;
  function recon(px, k) {                              // reconstruct a 64-pixel image from its first k scores
    var z = [], out = DG.mean.slice(), j, p;
    for (j = 0; j < k; j++) { var s = 0; for (p = 0; p < 64; p++) s += (px[p] - DG.mean[p]) * DG.components[j][p]; z.push(s); }
    for (j = 0; j < k; j++) for (p = 0; p < 64; p++) out[p] += z[j] * DG.components[j][p];
    var e = 0; for (p = 0; p < 64; p++) e += (px[p] - out[p]) * (px[p] - out[p]);
    return { img: out, err: e, z: z };
  }
  function cumRatio() { var tot = DG.variance.reduce(function (a, b) { return a + b; }, 0), c = 0; return DG.variance.map(function (v) { c += v; return c / tot; }); }
  function kFor(frac) { var c = cumRatio(); for (var k = 0; k < 64; k++) if (c[k] >= frac) return k + 1; return 64; }

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 3 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function tbl(cols, rows, hi) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r, k) { return "<tr" + (hi === k ? ' class="pc-hi"' : "") + ">" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }
  function sq(z) { return (z < 0 ? "(" + f(z, 2) + ")" : f(z, 2)) + "^2"; }
  function pt(x, k) { return "(" + f(x[0], k) + ", " + f(x[1], k) + ")"; }
  function mat(S, k) { return "\\begin{pmatrix} " + f(S[0][0], k) + " & " + f(S[0][1], k) + " \\\\ " + f(S[1][0], k) + " & " + f(S[1][1], k) + " \\end{pmatrix}"; }

  /* ---------- layout ---------- */
  var INK = "#1f2933", MUTED = "#7b8794", RED = "#c0392b", BLUE = "#1d4ed8", GREEN = "#16a34a", AMBER = "#d97706", PURPLE = "#7c3aed";
  app.innerHTML =
    '<div id="pc-bar"></div>' +
    '<div class="pc-main">' +
    '  <div class="pc-plotbox"><svg id="pc-top" viewBox="0 0 420 330" role="img" aria-label="The points, the direction and the projections"></svg>' +
    '    <div class="st-legend" id="pc-legend"></div>' +
    '    <svg id="pc-bot" viewBox="0 0 420 220" class="pc-bot" role="img" aria-label="Second plot"></svg></div>' +
    '  <div class="pc-exp"><div id="pc-card"></div></div>' +
    '</div>' +
    '<div class="st-sec"><h2>Try it yourself</h2>' +
    '  <p>Tap or click the plane to add a point; tap a point to remove it. Turn the direction u with the slider: the purple line, the projections and the variance along u update, next to the principal components computed from the covariance matrix.</p>' +
    '  <div class="s2d-row"><span class="s2d-label">angle of u</span><input type="range" id="pc-ang" min="0" max="179" value="20" step="1"><span id="pc-angv">20°</span>' +
    '    <button type="button" id="pc-five">Five points</button><button type="button" id="pc-clear">Clear</button></div>' +
    '  <svg id="pc-play" viewBox="0 0 420 330" role="img" aria-label="Plane for your own points"></svg>' +
    '  <div class="s2d-stats" id="pc-stat"></div></div>';
  var top = app.querySelector("#pc-top"), bot = app.querySelector("#pc-bot"), card = app.querySelector("#pc-card"), play = app.querySelector("#pc-play");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }

  /* ---------- the plane (equal scales) ---------- */
  function frame(svg, R, step) {
    clear(svg); svg.setAttribute("viewBox", "0 0 420 330");
    var l = 34, r = 10, t = 10, b = 30, W = 420, H = 330, s = Math.min((W - l - r) / (R.x1 - R.x0), (H - t - b) / (R.y1 - R.y0));
    var cx = (l + W - r) / 2, cy = (t + H - b) / 2, mx = (R.x0 + R.x1) / 2, my = (R.y0 + R.y1) / 2;
    var A = { X: function (v) { return cx + (v - mx) * s; }, Y: function (v) { return cy - (v - my) * s; }, iX: function (p) { return mx + (p - cx) / s; }, iY: function (p) { return my - (p - cy) / s; }, l: l, r: W - r, t: t, b: H - b, s: s };
    A.x0 = A.iX(l); A.x1 = A.iX(W - r); A.y0 = A.iY(H - b); A.y1 = A.iY(t);
    el("rect", { x: l, y: t, width: W - l - r, height: H - t - b, fill: "#fcfcfd", stroke: "#cbd2d9" }, svg);
    step = step || 1;
    for (var g = Math.ceil(A.x0 / step) * step; g <= A.x1; g += step) { el("line", { x1: A.X(g), x2: A.X(g), y1: t, y2: H - b, stroke: Math.abs(g) < 1e-9 ? "#cbd2d9" : "#eef0f2" }, svg); txt(A.X(g), H - b + 13, f(g, 1), { "text-anchor": "middle", "font-size": 10, fill: MUTED }, svg); }
    for (g = Math.ceil(A.y0 / step) * step; g <= A.y1; g += step) { el("line", { x1: l, x2: W - r, y1: A.Y(g), y2: A.Y(g), stroke: Math.abs(g) < 1e-9 ? "#cbd2d9" : "#eef0f2" }, svg); txt(l - 4, A.Y(g) + 3.5, f(g, 1), { "text-anchor": "end", "font-size": 10, fill: MUTED }, svg); }
    txt((l + W - r) / 2, H - 3, "x₁", { "text-anchor": "middle", "font-size": 11.5, fill: INK }, svg);
    txt(10, (t + H - b) / 2, "x₂", { "text-anchor": "middle", "font-size": 11.5, fill: INK }, svg);
    return A;
  }
  function dirLine(svg, A, m, u, col, w, dash) {
    var L = 40; el("line", { x1: A.X(m[0] - L * u[0]), y1: A.Y(m[1] - L * u[1]), x2: A.X(m[0] + L * u[0]), y2: A.Y(m[1] + L * u[1]), stroke: col, "stroke-width": w || 2, "stroke-dasharray": dash || "" }, svg);
  }
  function arrow(svg, A, m, v, col, lab) {
    var x2 = A.X(m[0] + v[0]), y2 = A.Y(m[1] + v[1]), x1 = A.X(m[0]), y1 = A.Y(m[1]), ang = Math.atan2(y2 - y1, x2 - x1);
    el("line", { x1: x1, y1: y1, x2: x2, y2: y2, stroke: col, "stroke-width": 3 }, svg);
    el("path", { d: "M" + x2 + "," + y2 + "L" + (x2 - 10 * Math.cos(ang - 0.4)) + "," + (y2 - 10 * Math.sin(ang - 0.4)) + "L" + (x2 - 10 * Math.cos(ang + 0.4)) + "," + (y2 - 10 * Math.sin(ang + 0.4)) + "z", fill: col }, svg);
    if (lab) txt(x2 + 6, y2 - 6, lab, { "font-size": 12, fill: col, "font-weight": 700, class: "pc-lab" }, svg);
  }
  function dots(svg, A, X, o) {
    o = o || {};
    X.forEach(function (x, i) {
      el("circle", { cx: A.X(x[0]), cy: A.Y(x[1]), r: o.r || 6, fill: o.col || BLUE, stroke: "#fff", "stroke-width": 1.2, opacity: o.op || 1 }, svg);
      if (o.labels) txt(A.X(x[0]) + 8, A.Y(x[1]) - 8, o.labels[i], { "font-size": 11, fill: INK, class: "pc-lab" }, svg);
    });
  }
  function projections(svg, A, X, m, u, col) {          // perpendicular drops onto the line through m along u
    X.forEach(function (x) { var z = dot([x[0] - m[0], x[1] - m[1]], u), p = [m[0] + z * u[0], m[1] + z * u[1]];
      el("line", { x1: A.X(x[0]), y1: A.Y(x[1]), x2: A.X(p[0]), y2: A.Y(p[1]), stroke: col || MUTED, "stroke-width": 1.4, "stroke-dasharray": "3 2" }, svg);
      el("circle", { cx: A.X(p[0]), cy: A.Y(p[1]), r: 3.6, fill: col || PURPLE }, svg); });
  }
  var RG5 = { x0: -0.5, x1: 6.5, y0: -0.5, y1: 6 };
  var LAB = ["A", "B", "C", "D", "E"];

  /* ---------- digit images ---------- */
  function image(svg, x, y, size, px, title, signed) {
    var c = size / 8, mx = 0; px.forEach(function (v) { mx = Math.max(mx, Math.abs(v)); });
    for (var p = 0; p < 64; p++) {
      var v = px[p], col;
      if (signed) { var q = Math.min(1, Math.abs(v) / mx); col = v >= 0 ? "rgba(29,78,216," + q.toFixed(3) + ")" : "rgba(192,57,43," + q.toFixed(3) + ")"; }
      else { var g = Math.round(255 * (1 - Math.max(0, Math.min(16, v)) / 16)); col = "rgb(" + g + "," + g + "," + g + ")"; }
      el("rect", { x: x + (p % 8) * c, y: y + Math.floor(p / 8) * c, width: c + 0.3, height: c + 0.3, fill: col }, svg);
    }
    el("rect", { x: x, y: y, width: size, height: size, fill: "none", stroke: "#cbd2d9" }, svg);
    if (title) txt(x + size / 2, y + size + 14, title, { "text-anchor": "middle", "font-size": 11, fill: INK }, svg);
  }

  /* ---------- bottom pictures ---------- */
  function axes(svg, x0, x1, y0, y1, xl, yl) {
    clear(svg); var H = 220, W = 420, l = 50, r = 12, t = 12, b = 34;
    svg.setAttribute("viewBox", "0 0 420 " + H);
    var A = { X: function (v) { return l + (v - x0) / (x1 - x0) * (W - l - r); }, Y: function (v) { return H - b - (v - y0) / (y1 - y0) * (H - t - b); }, l: l, r: W - r, t: t, b: H - b };
    el("rect", { x: l, y: t, width: W - l - r, height: H - t - b, fill: "#fcfcfd", stroke: "#cbd2d9" }, svg);
    txt((l + W - r) / 2, H - 4, xl, { "text-anchor": "middle", "font-size": 11.5, fill: INK }, svg);
    txt(12, (t + H - b) / 2, yl, { "text-anchor": "middle", "font-size": 11.5, fill: INK, transform: "rotate(-90 12 " + (t + H - b) / 2 + ")" }, svg);
    return A;
  }
  function path(svg, A, pts, col, dash) { var d = ""; pts.forEach(function (p, k) { d += (k ? "L" : "M") + A.X(p[0]).toFixed(1) + "," + A.Y(p[1]).toFixed(1); }); el("path", { d: d, fill: "none", stroke: col, "stroke-width": 2, "stroke-dasharray": dash || "" }, svg); }
  function drawBot(sh) {
    var s = sh.bot; if (!s) { bot.style.display = "none"; return; } bot.style.display = "";
    var A, k;
    if (s.type === "theta") {                            // variance along u against its angle
      A = axes(bot, 0, 180, 0, 5, "angle of u (degrees)", "variance along u");
      [0, 1, 2, 3, 4, 5].forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: "#eef0f2" }, bot); txt(A.l - 4, A.Y(v) + 3.5, v, { "text-anchor": "end", "font-size": 10, fill: MUTED }, bot); });
      [0, 45, 90, 135, 180].forEach(function (v) { txt(A.X(v), A.b + 13, v + "°", { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
      var pts = []; for (k = 0; k <= 180; k += 2) pts.push([k, quad(S5, unit(k))]);
      path(bot, A, pts, PURPLE);
      [[E5.l[0], GREEN, "λ₁ = " + f(E5.l[0])], [E5.l[1], AMBER, "λ₂ = " + f(E5.l[1])]].forEach(function (q) { el("line", { x1: A.l, x2: A.r, y1: A.Y(q[0]), y2: A.Y(q[0]), stroke: q[1], "stroke-dasharray": "5 4" }, bot); txt(A.r - 4, A.Y(q[0]) - 5, q[2], { "text-anchor": "end", "font-size": 10.5, fill: q[1], class: "pc-lab" }, bot); });
      el("circle", { cx: A.X(s.deg), cy: A.Y(quad(S5, unit(s.deg))), r: 5, fill: PURPLE }, bot);
    } else if (s.type === "strip") {                     // scores on the PC1 line, with the PC2 scores as error bars
      A = axes(bot, -3.5, 3.5, -1.2, 1.2, "score on PC1, z₁", "z₂");
      el("line", { x1: A.l, x2: A.r, y1: A.Y(0), y2: A.Y(0), stroke: GREEN, "stroke-width": 2 }, bot);
      [-3, -2, -1, 0, 1, 2, 3].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
      [-1, 0, 1].forEach(function (v) { txt(A.l - 4, A.Y(v) + 3.5, v, { "text-anchor": "end", "font-size": 10, fill: MUTED }, bot); });
      Z1.forEach(function (z, i) {
        if (s.err) el("line", { x1: A.X(z), x2: A.X(z), y1: A.Y(0), y2: A.Y(Z2[i]), stroke: RED, "stroke-width": 2 }, bot);
        el("circle", { cx: A.X(z), cy: A.Y(s.err ? Z2[i] : 0), r: 5, fill: BLUE }, bot);
        var same = s.err ? [i] : Z1.map(function (w, j) { return j; }).filter(function (j) { return Math.abs(Z1[j] - z) < 1e-9; });
        if (same[0] === i) txt(A.X(z) + 6, A.Y(s.err ? Z2[i] : 0) - 7, same.map(function (j) { return LAB[j]; }).join(", "), { "font-size": 10.5, fill: INK, class: "pc-lab" }, bot);
      });
      if (!s.err) txt(A.r - 4, A.t + 14, "A and B (also C and D) share a score", { "text-anchor": "end", "font-size": 10.5, fill: MUTED }, bot);
    } else if (s.type === "cum") {                       // explained variance of the digits
      var c = cumRatio(), r = DG.variance.map(function (v) { return v / DG.variance.reduce(function (a, b) { return a + b; }, 0); });
      A = axes(bot, 0, 64, 0, 1, "number of components k", "explained variance");
      [0, 0.25, 0.5, 0.75, 0.9, 1].forEach(function (v) { el("line", { x1: A.l, x2: A.r, y1: A.Y(v), y2: A.Y(v), stroke: v === 0.9 ? "#f5d0a9" : "#eef0f2" }, bot); txt(A.l - 4, A.Y(v) + 3.5, f(v, 2), { "text-anchor": "end", "font-size": 10, fill: MUTED }, bot); });
      [1, 10, 21, 29, 40, 64].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
      var bw = (A.r - A.l) / 64 * 0.7;
      r.forEach(function (v, j) { el("rect", { x: A.X(j + 1) - bw / 2, y: A.Y(v), width: bw, height: A.Y(0) - A.Y(v), fill: AMBER, opacity: 0.8 }, bot); });
      path(bot, A, c.map(function (v, j) { return [j + 1, v]; }), GREEN);
      if (s.k) el("line", { x1: A.X(s.k), x2: A.X(s.k), y1: A.t, y2: A.b, stroke: INK, "stroke-dasharray": "3 3" }, bot);
    } else if (s.type === "recerr") {                    // reconstruction error of the sample digit against k
      var ks = []; for (k = 0; k <= 64; k++) ks.push([k, recon(DG.samples[s.si].pixels, k).err]);
      var mx = ks[0][1];
      A = axes(bot, 0, 64, 0, mx * 1.05, "number of components k", "squared error ‖x − x̂‖²");
      [0, mx / 2, mx].forEach(function (v) { txt(A.l - 4, A.Y(v) + 3.5, Math.round(v), { "text-anchor": "end", "font-size": 10, fill: MUTED }, bot); });
      [0, 10, 20, 30, 40, 50, 64].forEach(function (v) { txt(A.X(v), A.b + 13, v, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, bot); });
      path(bot, A, ks, RED);
      el("circle", { cx: A.X(s.k), cy: A.Y(recon(DG.samples[s.si].pixels, s.k).err), r: 5, fill: RED }, bot);
    }
  }

  /* ---------- top pictures ---------- */
  function drawTop(sh) {
    var t = sh.top || {}, A;
    if (t.five) {
      var X = t.X || P5, R = t.R || RG5, m = meanOf(X);
      A = frame(top, R, t.step || 1);
      if (t.u) { dirLine(top, A, m, t.u, PURPLE, 2, "6 4"); projections(top, A, X, m, t.u, PURPLE); }
      if (t.pcs) { var E = eig2(cov(X)), sc = t.pcScale || 1; arrow(top, A, m, [E.v[0][0] * Math.sqrt(E.l[0]) * sc, E.v[0][1] * Math.sqrt(E.l[0]) * sc], GREEN, "PC1"); arrow(top, A, m, [E.v[1][0] * Math.sqrt(E.l[1]) * sc, E.v[1][1] * Math.sqrt(E.l[1]) * sc], AMBER, "PC2"); }
      if (t.recon) { dirLine(top, A, m, E5.v[0], GREEN, 1.6); P5.forEach(function (x, i) { el("line", { x1: A.X(x[0]), y1: A.Y(x[1]), x2: A.X(R5[i][0]), y2: A.Y(R5[i][1]), stroke: RED, "stroke-width": 2.2 }, top); el("circle", { cx: A.X(R5[i][0]), cy: A.Y(R5[i][1]), r: 4, fill: GREEN }, top); }); }
      if (t.mean) { el("circle", { cx: A.X(m[0]), cy: A.Y(m[1]), r: 6, fill: "none", stroke: INK, "stroke-width": 2 }, top); txt(A.X(m[0]) + 9, A.Y(m[1]) + 15, "mean", { "font-size": 11, fill: INK, class: "pc-lab" }, top); }
      dots(top, A, X, { labels: t.labels ? LAB : null });
    } else if (t.digits) {
      clear(top); top.setAttribute("viewBox", "0 0 420 330");
      if (!DG) { txt(210, 160, "loading the digits …", { "text-anchor": "middle", "font-size": 14, fill: MUTED }, top); return; }
      if (t.digits === "comps") {
        image(top, 20, 20, 110, DG.mean, "mean image", false);
        for (var j = 0; j < 6; j++) image(top, 150 + (j % 3) * 88, 20 + Math.floor(j / 3) * 150, 76, DG.components[j], "PC" + (j + 1) + " (" + f(100 * DG.variance[j] / DG.variance.reduce(function (a, b) { return a + b; }, 0), 1) + " %)", true);
        txt(20, 170, "blue: +, red: −", { "font-size": 11, fill: MUTED }, top);
      } else {
        var smp = DG.samples[t.si], rc = recon(smp.pixels, t.k);
        image(top, 20, 40, 180, smp.pixels, "original (digit " + smp.label + ")", false);
        image(top, 220, 40, 180, rc.img, "from k = " + t.k + " components", false);
        txt(210, 290, "squared error " + f(rc.err, 1) + " of " + f(recon(smp.pixels, 0).err, 1) + " (mean image only)", { "text-anchor": "middle", "font-size": 12, fill: INK }, top);
      }
    }
  }
  function draw() {
    drawTop(show); drawBot(show);
    app.querySelector("#pc-legend").innerHTML = (show.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }

  /* ---------- the steps ---------- */
  var degPick = 20, kPick = 10, sPick = 0, unitPick = 0;
  var DEGS = [0, 20, 45, 90, 135];
  function getSteps() {
    var st = [], u = unit(degPick), zs = C5.map(function (x) { return dot(x, u); }), vu = varAlong(P5, u);
    var L1 = E5.l[0], L2 = E5.l[1], v1 = E5.v[0];
    // ---------------- 1 · spread ----------------
    st.push({ phase: "c", title: "Centre the data",
      text: "Five points in the plane: A = (1, 2), B = (2, 1), C = (3, 4), D = (4, 3), E = (5, 5). They spread mostly along a diagonal. Principal component analysis (PCA) looks for the directions in which data vary most, so it only cares about spread, not position: the first step is to subtract the mean $\\bar{\\mathbf x} = (3, 3)$ from every point. The centred points $\\tilde{\\mathbf x}_i = \\mathbf x_i - \\bar{\\mathbf x}$ are listed in the table; they add up to zero.",
      tex: ["\\begin{aligned} \\bar{\\mathbf x} &= \\tfrac15 \\big((1,2) + (2,1) + (3,4) \\\\ &\\qquad + (4,3) + (5,5)\\big) \\\\ &= (3,\\ 3) \\end{aligned}"],
      html: tbl(["point", "x", "x − x̄"], P5.map(function (x, i) { return [LAB[i], pt(x, 0), pt(C5[i], 0)]; })),
      show: { top: { five: true, labels: true, mean: true }, legend: [[BLUE, "the five points"], [INK, "their mean"]] } });
    st.push({ phase: "c", title: "Variance along a direction",
      text: "Pick a direction, a unit vector $\\mathbf u = (\\cos\\theta, \\sin\\theta)$, and drop every centred point perpendicularly onto the line along $\\mathbf u$ (purple). The <b>score</b> of a point is its signed position on that line, $z_i = \\tilde{\\mathbf x}_i^\\top \\mathbf u$, and the variance of the scores measures how much of the spread this one direction captures. With $\\theta = " + degPick + "°$ the scores are " + zs.map(function (z) { return f(z, 2); }).join(", ") + " and their variance is " + f(vu) + ". Try the angles: the variance is largest at 45° (along the diagonal) and smallest at 135°. The curve below shows it for every angle.",
      tex: ["z_i = \\tilde{\\mathbf x}_i^\\top \\mathbf u, \\qquad \\operatorname{Var}(z) = \\frac{1}{n-1}\\sum_i z_i^2", "\\begin{aligned} \\operatorname{Var}(z) &= \\tfrac{1}{4}\\big(" + zs.slice(0, 3).map(function (z) { return sq(z); }).join(" + ") + " \\\\ &\\qquad + " + zs.slice(3).map(function (z) { return sq(z); }).join(" + ") + "\\big) \\\\ &= " + f(vu) + " \\end{aligned}"],
      html: '<div class="pc-btns">' + DEGS.map(function (d) { return '<button type="button" data-deg="' + d + '"' + (d === degPick ? ' class="on"' : "") + ">θ = " + d + "°</button>"; }).join("") + "</div>",
      show: { top: { five: true, u: u }, bot: { type: "theta", deg: degPick }, legend: [[PURPLE, "direction u and the projections"], [GREEN, "below: λ₁ (the maximum)"]] } });
    st.push({ phase: "c", title: "The covariance matrix",
      text: "The variance along any direction can be computed from one small matrix, the <b>covariance matrix</b> $S = \\tfrac{1}{n-1}\\tilde X^\\top \\tilde X$. Its diagonal holds the variances of $x_1$ and $x_2$ (2.5 each), its off-diagonal the covariance (2: the two features rise together). Because $z = \\tilde X \\mathbf u$, the variance of the scores is $\\tfrac{1}{n-1}\\mathbf u^\\top \\tilde X^\\top \\tilde X \\mathbf u = \\mathbf u^\\top S \\mathbf u$. For $\\theta = " + degPick + "°$ that gives " + f(quad(S5, u)) + ", the same number as before. For two features the curve is $2.5 + 2\\sin 2\\theta$: largest, 4.5, at 45°.",
      tex: ["S = \\tfrac14 \\begin{pmatrix} 4+1+0+1+4 & 2+2+0+0+4 \\\\ 2+2+0+0+4 & 1+4+1+0+4 \\end{pmatrix} = " + mat(S5, 2),
        "\\mathbf u^\\top S \\mathbf u = 2.5\\cos^2\\theta + 2 \\cdot 2\\cos\\theta\\sin\\theta + 2.5\\sin^2\\theta = " + f(quad(S5, u))],
      show: { top: { five: true, u: u }, bot: { type: "theta", deg: degPick }, legend: [[PURPLE, "direction u"], [GREEN, "below: uᵀSu for every angle"]] } });
    // ---------------- 2 · derivation ----------------
    st.push({ phase: "d", title: "Maximise uᵀSu: a Lagrange multiplier",
      text: "The first principal component is the unit vector with the largest variance: maximise $\\mathbf u^\\top S \\mathbf u$ subject to $\\mathbf u^\\top \\mathbf u = 1$ (without the constraint, longer vectors would always win). Add the constraint with a multiplier $\\lambda$ and set the gradient to zero: $2S\\mathbf u - 2\\lambda \\mathbf u = 0$, i.e. $S\\mathbf u = \\lambda \\mathbf u$. So every candidate is an <b>eigenvector</b> of $S$. Its variance is $\\mathbf u^\\top S \\mathbf u = \\lambda\\,\\mathbf u^\\top \\mathbf u = \\lambda$: the eigenvalue <i>is</i> the variance along that direction, and the best direction is the eigenvector with the <b>largest eigenvalue</b>.",
      tex: ["\\max_{\\mathbf u}\\ \\mathbf u^\\top S \\mathbf u \\quad \\text{s.t. } \\mathbf u^\\top \\mathbf u = 1", "\\mathcal L = \\mathbf u^\\top S \\mathbf u - \\lambda(\\mathbf u^\\top \\mathbf u - 1), \\qquad \\nabla_{\\mathbf u} \\mathcal L = 2S\\mathbf u - 2\\lambda\\mathbf u = 0", "S\\mathbf u = \\lambda \\mathbf u \\ \\Rightarrow\\ \\mathbf u^\\top S \\mathbf u = \\lambda"],
      show: { top: { five: true, pcs: true, u: v1 }, bot: { type: "theta", deg: 45 }, legend: [[GREEN, "PC1 (length √λ₁)"], [AMBER, "PC2"], [PURPLE, "the best direction"]] } });
    st.push({ phase: "d", title: "The 2×2 eigenproblem by hand",
      text: "Eigenvalues solve $\\det(S - \\lambda I) = 0$. For our $S$ that is $(2.5 - \\lambda)^2 - 2^2 = 0$, so $2.5 - \\lambda = \\pm 2$: $\\lambda_1 = 4.5$ and $\\lambda_2 = 0.5$. The eigenvector of $\\lambda_1$ solves $(S - 4.5 I)\\mathbf v = 0$, i.e. $-2v_1 + 2v_2 = 0$: $\\mathbf v_1 = (1, 1)/\\sqrt 2$, the diagonal at 45°, exactly where the curve peaked. The second, $\\mathbf v_2 = (1, -1)/\\sqrt 2$ (any sign), is perpendicular to it. The arrows are drawn $\\sqrt{\\lambda}$ long, one standard deviation along each component.",
      tex: ["\\det(S - \\lambda I) = (2.5 - \\lambda)^2 - 4 = 0 \\ \\Rightarrow\\ \\lambda_1 = 4.5,\\ \\lambda_2 = 0.5", "(S - 4.5I)\\mathbf v = \\begin{pmatrix} -2 & 2 \\\\ 2 & -2 \\end{pmatrix}\\mathbf v = 0 \\ \\Rightarrow\\ \\mathbf v_1 = \\tfrac{1}{\\sqrt2}(1,\\ 1)"],
      show: { top: { five: true, pcs: true, labels: true }, legend: [[GREEN, "PC1 = (1, 1)/√2, √4.5 long"], [AMBER, "PC2 = (−1, 1)/√2, √0.5 long"]] } });
    st.push({ phase: "d", title: "The second component and the total variance",
      text: "The second component maximises the variance among directions <b>perpendicular</b> to the first; the same Lagrange argument with the extra constraint $\\mathbf u^\\top \\mathbf v_1 = 0$ gives the next eigenvector, $\\mathbf v_2$, with variance $\\lambda_2 = 0.5$. Because $S$ is symmetric its eigenvectors are orthogonal, and $S$ splits into one piece per component. The total variance (the trace, $2.5 + 2.5 = 5$) is shared out: $4.5 + 0.5 = 5$. PC1 alone explains $4.5/5 = 90\\,\\%$ of the spread: the five points are almost one-dimensional.",
      tex: ["S = \\lambda_1 \\mathbf v_1 \\mathbf v_1^\\top + \\lambda_2 \\mathbf v_2 \\mathbf v_2^\\top = 4.5 \\cdot \\tfrac12\\begin{pmatrix} 1 & 1 \\\\ 1 & 1 \\end{pmatrix} + 0.5 \\cdot \\tfrac12\\begin{pmatrix} 1 & -1 \\\\ -1 & 1 \\end{pmatrix}", "\\operatorname{tr} S = 5 = \\lambda_1 + \\lambda_2, \\qquad \\frac{\\lambda_1}{\\lambda_1 + \\lambda_2} = \\frac{4.5}{5} = 0.9"],
      show: { top: { five: true, pcs: true }, legend: [[GREEN, "PC1: 90 %"], [AMBER, "PC2: 10 %"]] } });
    // ---------------- 3 · project and reconstruct ----------------
    st.push({ phase: "p", title: "Scores: one number per point",
      text: "Keeping only PC1 replaces every point by one number, its score $z_{i1} = \\tilde{\\mathbf x}_i^\\top \\mathbf v_1$. For point A = (1, 2): $\\tilde{\\mathbf x}_A = (-2, -1)$ and $z = (-2 - 1)/\\sqrt 2 = -2.121$. The table lists all five, together with the PC2 scores we are about to throw away. The strip below shows the PC1 scores on a line: the order and spacing of the points along the diagonal survive. Their variance is exactly $\\lambda_1 = 4.5$.",
      tex: ["z_{i1} = \\tilde{\\mathbf x}_i^\\top \\mathbf v_1 = \\frac{\\tilde x_{i1} + \\tilde x_{i2}}{\\sqrt 2}, \\qquad \\tfrac14 \\sum_i z_{i1}^2 = \\tfrac14 \\cdot \\tfrac{9 + 9 + 1 + 1 + 16}{2} = 4.5"],
      html: tbl(["point", "x − x̄", "z₁ (PC1)", "z₂ (PC2)"], P5.map(function (x, i) { return [LAB[i], pt(C5[i], 0), f(Z1[i], 3), f(Z2[i], 3)]; })),
      show: { top: { five: true, u: v1, labels: true }, bot: { type: "strip" }, legend: [[PURPLE, "projections onto PC1"], [BLUE, "below: the scores"]] } });
    st.push({ phase: "p", title: "Reconstruction: what is lost",
      text: "Mapping the scores back gives the <b>reconstruction</b> $\\hat{\\mathbf x}_i = \\bar{\\mathbf x} + z_{i1}\\mathbf v_1$, a point on the PC1 line (green): for A it is $(3, 3) - 2.121 \\cdot (0.707, 0.707) = (1.5, 1.5)$. The error $\\mathbf x_i - \\hat{\\mathbf x}_i$ (red) points along PC2 and has length $|z_{i2}|$. By Pythagoras every squared distance from the mean splits into a kept part and a lost part, $\\lVert\\tilde{\\mathbf x}_i\\rVert^2 = z_{i1}^2 + z_{i2}^2$. Summed: total $20 = 18 + 2$, and the lost part is $(n-1)\\lambda_2 = 4 \\cdot 0.5 = 2$. So <b>maximising the kept variance is the same as minimising the reconstruction error</b>: PCA is also the best-fitting line.",
      tex: ["\\hat{\\mathbf x}_i = \\bar{\\mathbf x} + z_{i1}\\mathbf v_1, \\qquad \\lVert \\mathbf x_i - \\hat{\\mathbf x}_i \\rVert^2 = z_{i2}^2", "\\sum_i \\lVert \\mathbf x_i - \\hat{\\mathbf x}_i \\rVert^2 = " + Z2.map(function (z) { return f(z * z, 1); }).join(" + ") + " = " + f(ERR, 3) + " = (n-1)\\lambda_2"],
      show: { top: { five: true, recon: true, labels: true }, bot: { type: "strip", err: true }, legend: [[GREEN, "reconstructions on the PC1 line"], [RED, "errors (along PC2)"]] } });
    var s1 = Math.sqrt(4 * L1), s2 = Math.sqrt(4 * L2);
    st.push({ phase: "p", title: "The same with the SVD",
      text: "In practice PCA is computed from the <b>singular value decomposition</b> of the centred data, $\\tilde X = U\\Sigma V^\\top$, without forming $S$ (more accurate, and faster when there are many features). Substituting gives $S = \\tfrac{1}{n-1}V\\Sigma^2V^\\top$: the columns of $V$ are the principal directions and $\\lambda_j = \\sigma_j^2/(n-1)$. For the five points $\\sigma_1 = \\sqrt{18} = " + f(s1) + "$ and $\\sigma_2 = \\sqrt 2 = " + f(s2) + "$. The scores are $\\tilde X V = U\\Sigma$. This is what scikit-learn's <code>PCA</code> does.",
      tex: ["\\tilde X = U \\Sigma V^\\top \\ \\Rightarrow\\ S = \\tfrac{1}{n-1} \\tilde X^\\top \\tilde X = V\\, \\tfrac{\\Sigma^2}{n-1}\\, V^\\top", "\\lambda_j = \\frac{\\sigma_j^2}{n-1}: \\quad \\frac{18}{4} = 4.5, \\quad \\frac{2}{4} = 0.5"],
      show: { top: { five: true, pcs: true }, bot: { type: "strip" }, legend: [[GREEN, "PC1"], [AMBER, "PC2"]] } });
    // ---------------- 4 · real data ----------------
    var ok = !!DG;
    st.push({ phase: "r", title: "64-pixel digits: how many components?",
      text: ok ? "Now 1,797 handwritten digits of 8 × 8 pixels: 64 features. The covariance matrix is 64 × 64, with 64 eigenvalues. The top row shows the mean image and the first six principal directions as images (blue: pixels that rise together, red: pixels that fall). Below, the share of the variance of each component (amber) and the running total $r_k$ (green), the <b>explained variance ratio</b> of the first $k$ components. The first component explains " + f(100 * DG.variance[0] / DG.variance.reduce(function (a, b) { return a + b; }, 0), 1) + " %; " + kFor(0.9) + " components keep 90 % of the variance and " + kFor(0.95) + " keep 95 %. A third of the numbers carry nearly all the variation." : "Loading the digits …",
      tex: !ok ? [] : ["r_k = \\frac{\\lambda_1 + \\dots + \\lambda_k}{\\lambda_1 + \\dots + \\lambda_{64}}, \\qquad r_{" + kFor(0.9) + "} \\ge 0.9"],
      show: { top: { digits: "comps" }, bot: ok ? { type: "cum", k: kFor(0.9) } : null, legend: [[AMBER, "below: ratio of each component"], [GREEN, "cumulative"]] } });
    var rcp = ok ? recon(DG.samples[sPick].pixels, kPick) : null;
    st.push({ phase: "r", title: "Reconstructing a digit",
      text: ok ? "Each digit can be rebuilt from its first $k$ scores: $\\hat{\\mathbf x} = \\bar{\\mathbf x} + \\sum_{j \\le k} z_j \\mathbf v_j$. Choose $k$ and a digit. With $k = 0$ only the mean image is left; a handful of components already give a recognisable shape, and with all 64 the reconstruction is exact. The curve shows the squared error against $k$; it falls fastest at the start, where the large eigenvalues are. Averaged over all digits, the error with $k$ components is the sum of the discarded eigenvalues times $(n-1)/n$, just as for the five points." : "Loading the digits …",
      tex: ok ? ["k = " + kPick + ":\\ \\ \\lVert \\mathbf x - \\hat{\\mathbf x} \\rVert^2 = " + f(rcp.err, 1) + " \\quad (k = 0:\\ " + f(recon(DG.samples[sPick].pixels, 0).err, 1) + ")"] : [],
      html: '<div class="pc-btns"><span>k:</span>' + [0, 1, 2, 5, 10, 20, 40, 64].map(function (k) { return '<button type="button" data-k="' + k + '"' + (k === kPick ? ' class="on"' : "") + ">" + k + "</button>"; }).join("") + "</div>" +
        '<div class="pc-btns"><span>digit:</span>' + (ok ? DG.samples.map(function (q, i) { return '<button type="button" data-si="' + i + '"' + (i === sPick ? ' class="on"' : "") + ">" + q.label + "</button>"; }).join("") : "") + "</div>",
      show: { top: { digits: "recon", si: sPick, k: kPick }, bot: ok ? { type: "recerr", si: sPick, k: kPick } : null, legend: [[RED, "below: squared error against k"]] } });
    var UX = [P5, scaled(P5, 10), standardised(scaled(P5, 10))][unitPick], US = cov(UX), UE = eig2(US);
    var UR = [RG5, { x0: -5, x1: 55, y0: -8, y1: 14 }, { x0: -2.2, x1: 2.2, y0: -2, y1: 2 }][unitPick];
    var ang = Math.atan2(UE.v[0][1], UE.v[0][0]) * 180 / Math.PI, E10 = eig2(cov(scaled(P5, 10)));
    var ANG10 = Math.atan2(E10.v[0][1], E10.v[0][0]) * 180 / Math.PI, PCT10 = 100 * E10.l[0] / (E10.l[0] + E10.l[1]);
    st.push({ phase: "r", title: "Units matter",
      text: "Variance depends on units. Measure $x_1$ in a unit ten times smaller (multiply it by 10): its variance grows a hundredfold to 250, and PC1 turns almost onto the $x_1$ axis, " + f(ANG10, 1) + "° instead of 45°, explaining " + f(PCT10, 1) + " % of a variance that is now mostly a matter of units. <b>Standardising</b> each feature (subtract the mean, divide by the standard deviation) removes the units: $S$ becomes the correlation matrix, and PC1 is back at 45°. Standardise whenever features are measured in different units; keep the raw scale when they share one (like pixel intensities).",
      tex: ["S = " + mat(US, 2) + ", \\quad \\lambda = " + f(UE.l[0], 2) + ",\\ " + f(UE.l[1], 2) + ", \\quad \\text{PC1 at } " + f(ang, 1) + "°"],
      html: '<div class="pc-btns">' + ["raw", "x₁ × 10", "x₁ × 10, standardised"].map(function (q, i) { return '<button type="button" data-unit="' + i + '"' + (i === unitPick ? ' class="on"' : "") + ">" + q + "</button>"; }).join("") + "</div>",
      show: { top: { five: true, X: UX, R: UR, pcs: true, step: [1, 10, 1][unitPick] }, legend: [[GREEN, "PC1"], [AMBER, "PC2"]] } });
    st.push({ phase: "r", title: "PCA in practice",
      text: "scikit-learn's <code>PCA</code> centres the data and uses the SVD; <code>explained_variance_</code> holds the $\\lambda_j$, <code>components_</code> the directions (one per row, each with an arbitrary sign), and <code>transform</code> / <code>inverse_transform</code> give scores and reconstructions. Choose $k$ from the explained-variance curve (often 90–95 %) or by the accuracy of a later model. PCA is linear: it can rotate and drop axes, but not unroll curved data, which is what t-SNE and UMAP (E3.5) are for. And the directions of largest variance are not necessarily those that separate classes.",
      html: '<pre class="pc-code">from sklearn.decomposition import PCA\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\n\npca = PCA(n_components=0.9)              # keep 90 % of the variance\nZ = pca.fit_transform(X)                  # scores\nprint(pca.n_components_, pca.explained_variance_ratio_.sum())\nX_hat = pca.inverse_transform(Z)          # reconstructions\n\nmixed_units = make_pipeline(StandardScaler(), PCA(n_components=2))</pre>',
      show: { top: { five: true, pcs: true, recon: true }, legend: [[GREEN, "PC1 and the reconstructions"], [RED, "what is lost"]] } });
    return st;
  }

  /* ---------- "Try it yourself" ---------- */
  var T = { X: P5.map(function (x) { return x.slice(); }), deg: 20 };
  function solveT() {
    var Pa = frame(play, RG5), stat = app.querySelector("#pc-stat"), u = unit(T.deg);
    if (T.X.length >= 2) {
      var S = cov(T.X), E = eig2(S), m = meanOf(T.X), tot = E.l[0] + E.l[1];
      dirLine(play, Pa, m, u, PURPLE, 2, "6 4"); projections(play, Pa, T.X, m, u, PURPLE);
      arrow(play, Pa, m, [E.v[0][0] * Math.sqrt(E.l[0]), E.v[0][1] * Math.sqrt(E.l[0])], GREEN, "PC1");
      arrow(play, Pa, m, [E.v[1][0] * Math.sqrt(Math.max(E.l[1], 0)), E.v[1][1] * Math.sqrt(Math.max(E.l[1], 0))], AMBER, "PC2");
      stat.innerHTML = T.X.length + " points. S = [[" + f(S[0][0], 3) + ", " + f(S[0][1], 3) + "], [" + f(S[1][0], 3) + ", " + f(S[1][1], 3) + "]]. Variance along u (" + T.deg + "°): <b>" + f(quad(S, u), 3) + "</b>. " +
        "PC1 at " + f(Math.atan2(E.v[0][1], E.v[0][0]) * 180 / Math.PI, 1) + "° with λ₁ = <b>" + f(E.l[0], 3) + "</b> (" + f(100 * E.l[0] / tot, 1) + " %), λ₂ = " + f(E.l[1], 3) + ".";
    } else stat.textContent = "Add at least two points.";
    dots(play, Pa, T.X, {});
    play._A = Pa;
  }
  play.addEventListener("click", function (ev) {
    var Pa = play._A, rc = play.getBoundingClientRect(), sx = 420 / rc.width, px = (ev.clientX - rc.left) * sx, py = (ev.clientY - rc.top) * sx;
    if (px < Pa.l || px > Pa.r || py < Pa.t || py > Pa.b) return;
    for (var i = 0; i < T.X.length; i++) if (Math.hypot(Pa.X(T.X[i][0]) - px, Pa.Y(T.X[i][1]) - py) < 9) { T.X.splice(i, 1); solveT(); return; }
    T.X.push([Pa.iX(px), Pa.iY(py)]); solveT();
  });
  app.querySelector("#pc-ang").addEventListener("input", function () { T.deg = parseInt(this.value, 10); app.querySelector("#pc-angv").textContent = T.deg + "°"; solveT(); });
  app.querySelector("#pc-five").addEventListener("click", function () { T.X = P5.map(function (x) { return x.slice(); }); solveT(); });
  app.querySelector("#pc-clear").addEventListener("click", function () { T.X = []; solveT(); });

  card.addEventListener("click", function (ev) {
    var b;
    if ((b = ev.target.closest("[data-deg]"))) { degPick = +b.getAttribute("data-deg"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-k]"))) { kPick = +b.getAttribute("data-k"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-si]"))) { sPick = +b.getAttribute("data-si"); stepper.refresh(); return; }
    if ((b = ev.target.closest("[data-unit]"))) { unitPick = +b.getAttribute("data-unit"); stepper.refresh(); return; }
  });

  var show = {};
  var stepper = Stepper({
    bar: app.querySelector("#pc-bar"), card: card,
    phases: [{ key: "c", label: "1 · Spread" }, { key: "d", label: "2 · Derivation" }, { key: "p", label: "3 · Project and rebuild" }, { key: "r", label: "4 · Real data" }],
    getSteps: getSteps,
    onStep: function (i, s) { show = s.show || {}; draw(); },
    playMs: 7000,
  });
  solveT();
  fetch("pca-digits.json").then(function (r) { return r.json(); }).then(function (d) { DG = d; stepper.refresh(); });
  window.PcaStepApi = { cov: cov, eig2: eig2, varAlong: varAlong, quad: quad, P5: P5, S5: S5, E5: E5, Z1: Z1, Z2: Z2, R5: R5, ERR: ERR,
    scaled: scaled, standardised: standardised, recon: function (px, k) { return recon(px, k); }, digits: function () { return DG; }, kFor: function (q) { return kFor(q); },
    steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
