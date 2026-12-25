/* Optimizers, step by step: gradient descent, momentum, RMSProp and Adam on two-parameter surfaces.
 * Part 1: the valley f = 0.1 x1^2 + 2 x2^2 (d2l §12.6's test function) and plain gradient descent, by hand and with its speed
 * limit. Part 2: momentum by hand, why the pushes add up along the valley and cancel across it, the best beta for a quadratic,
 * and Goh's interactive figure (Distill, CC BY 4.0, self-hosted). Part 3: RMSProp and Adam by hand, with the derivation of Adam's
 * bias correction. Part 4: a race on three surfaces where a different optimizer wins each time, and how to choose.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * demo-builds/check_optim.py checks every path against NumPy and torch.optim (SGD, SGD with momentum, RMSprop, Adam).
 * URL hash: #step=N; for "Race it yourself": #surface=valley|rotated|plateau|banana.
 */
function OptimDemo() {
  "use strict";
  var U = window.StepperUtil;
  var app = document.getElementById("app");

  /* ---------- data ---------- */
  var START = [-5, -2], C45 = Math.SQRT1_2;
  var SURF = {
    valley: { name: "valley", label: "Valley", dom: [-5.8, 1.8, -2.6, 2.6], start: [-5, -2],
      f: function (p) { return 0.1 * p[0] * p[0] + 2 * p[1] * p[1]; },
      g: function (p) { return [0.2 * p[0], 4 * p[1]]; } },
    rotated: { name: "rotated valley", label: "Rotated valley", dom: [-5.6, 3, -5.6, 3], start: [C45 * (-5) - C45 * (-2), C45 * (-5) + C45 * (-2)],
      f: function (p) { var a = C45 * (p[0] + p[1]), b = C45 * (p[1] - p[0]); return 0.1 * a * a + 2 * b * b; },
      g: function (p) { var a = C45 * (p[0] + p[1]), b = C45 * (p[1] - p[0]), ga = 0.2 * a, gb = 4 * b; return [C45 * (ga - gb), C45 * (ga + gb)]; } },
    plateau: { name: "plateau", label: "Plateau", dom: [-5.8, 1.8, -2.6, 2.6], start: [-5, -2],
      f: function (p) { return 1 - Math.exp(-(0.1 * p[0] * p[0] + 2 * p[1] * p[1]) / 3); },
      g: function (p) { var e = Math.exp(-(0.1 * p[0] * p[0] + 2 * p[1] * p[1]) / 3) / 3; return [e * 0.2 * p[0], e * 4 * p[1]]; } },
    banana: { name: "banana (Rosenbrock)", label: "Banana", dom: [-2, 2, -1, 3], start: [-1.5, 2.5],
      f: function (p) { var a = 1 - p[0], b = p[1] - p[0] * p[0]; return a * a + 10 * b * b; },
      g: function (p) { var b = p[1] - p[0] * p[0]; return [-2 * (1 - p[0]) - 40 * p[0] * b, 20 * b]; } },
  };
  var OPT = [
    { key: "gd", label: "gradient descent", col: "#52606d", lr: 0.4 },
    { key: "mom", label: "momentum", col: "#1d4ed8", lr: 0.4, beta: 0.5 },
    { key: "rms", label: "RMSProp", col: "#16a34a", lr: 0.3 },
    { key: "adam", label: "Adam", col: "#b42318", lr: 0.3 },
  ];
  var hash = U.readHash();

  /* ---------- the maths ---------- */
  // one optimizer, n steps; returns the points, losses and the state after every step
  function run(S, kind, lr, n, o) {
    o = o || {};
    var p = (o.p0 || S.start).slice(), v = [0, 0], m = [0, 0], s = [0, 0], beta = o.beta == null ? 0.5 : o.beta,
      gamma = 0.9, b1 = 0.9, b2 = 0.999, pts = [p.slice()], fs = [S.f(p)], log = [];
    for (var t = 1; t <= n; t++) {
      var g = S.g(p), step = [0, 0];
      for (var k = 0; k < 2; k++) {
        if (kind === "gd") step[k] = lr * g[k];
        else if (kind === "mom") { v[k] = beta * v[k] + g[k]; step[k] = lr * v[k]; }
        else if (kind === "rms") { s[k] = gamma * s[k] + (1 - gamma) * g[k] * g[k]; step[k] = lr * g[k] / (Math.sqrt(s[k]) + 1e-6); }
        else { m[k] = b1 * m[k] + (1 - b1) * g[k]; s[k] = b2 * s[k] + (1 - b2) * g[k] * g[k];
          step[k] = lr * (m[k] / (1 - Math.pow(b1, t))) / (Math.sqrt(s[k] / (1 - Math.pow(b2, t))) + 1e-8); }
      }
      log.push({ t: t, p: p.slice(), g: g, v: v.slice(), m: m.slice(), s: s.slice(), step: step.slice() });
      p = [p[0] - step[0], p[1] - step[1]];
      if (!isFinite(p[0]) || !isFinite(p[1]) || Math.abs(p[0]) > 1e6 || Math.abs(p[1]) > 1e6) { pts.push(p); fs.push(Infinity); break; }
      pts.push(p.slice()); fs.push(S.f(p));
    }
    return { pts: pts, fs: fs, log: log };
  }
  function firstBelow(fs, tol) { for (var i = 0; i < fs.length; i++) if (fs[i] < tol) return i; return -1; }
  function biasTable(ts) { return ts.map(function (t) { var c1 = 1 - Math.pow(0.9, t), c2 = 1 - Math.pow(0.999, t); return { t: t, c1: c1, c2: c2, ratio: c1 / Math.sqrt(c2) }; }); }
  var KAPPA = 4 / 0.2, BSTAR = Math.pow((Math.sqrt(KAPPA) - 1) / (Math.sqrt(KAPPA) + 1), 2), ESTAR = 4 / Math.pow(Math.sqrt(0.2) + 2, 2), EGD = 2 / (0.2 + 4);

  /* ---------- formatting ---------- */
  function f(v, k) {
    if (!isFinite(v)) return "–";
    if (Math.abs(v) < 5e-13) return "0";
    var s = v.toFixed(k == null ? 4 : k);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    if (s === "-0") s = "0";
    return s;
  }
  function sci(v) {
    if (!isFinite(v)) return "diverged";
    if (v === 0) return "0";
    if (v >= 0.01) return f(v, 3);
    var e = Math.floor(Math.log10(v)), mnt = v / Math.pow(10, e);
    if (+mnt.toFixed(2) >= 10) { mnt /= 10; e += 1; }
    return mnt.toFixed(2) + "×10^" + e;
  }
  function sciTex(v) { var s = sci(v); return s.indexOf("^") < 0 ? s : s.replace("×10^", " \\times 10^{") + "}"; }
  function sciHtml(v) { var s = sci(v); return s.indexOf("^") < 0 ? s : s.replace(/×10\^(-?\d+)/, "×10<sup>$1</sup>"); }
  function vec(p, k) { return "(" + f(p[0], k) + ",\\ " + f(p[1], k) + ")"; }
  function tbl(cols, rows) {
    return '<div class="st-wrap"><table class="st-tbl"><tr>' + cols.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>" +
      rows.map(function (r) { return "<tr>" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</table></div>";
  }

  /* ---------- layout ---------- */
  var INK = "#1f2933", MUTED = "#7b8794", AMBER = "#d97706", PURPLE = "#7c3aed";
  app.innerHTML =
    '<div id="op-bar"></div>' +
    '<div class="op-main">' +
    '  <div class="op-plotbox" id="op-plotbox"><svg id="op-plot" role="img" aria-label="Contour plot of the surface with optimizer paths"></svg>' +
    '    <div class="st-legend" id="op-legend"></div>' +
    '    <svg id="op-loss" viewBox="0 0 420 200" class="op-loss" role="img" aria-label="Loss against step, logarithmic scale"></svg></div>' +
    '  <div class="op-exp"><div id="op-card"></div></div>' +
    '</div>' +
    '<div class="op-frame" id="op-frame"></div>' +
    '<div class="st-sec"><h2>Race it yourself</h2>' +
    '  <p>Pick a surface, set each optimizer\'s learning rate, then press <b>Race</b>. Click on the plot to choose a new starting point.</p>' +
    '  <div class="s2d-row"><span class="s2d-label">Surface</span><select id="op-surf"><option value="valley">Valley</option><option value="rotated">Rotated valley</option><option value="plateau">Plateau</option><option value="banana">Banana (Rosenbrock)</option></select>' +
    '    <span class="s2d-label">Steps</span><select id="op-n"><option>40</option><option>100</option><option>300</option></select></div>' +
    '  <div class="op-lrs" id="op-lrs"></div>' +
    '  <div class="s2d-row"><span class="s2d-label">Momentum β</span><input type="range" id="op-beta" min="0" max="0.95" step="0.05"><span class="s2d-val" id="op-betav"></span></div>' +
    '  <div class="s2d-row"><button type="button" id="op-race">Race</button><button type="button" id="op-reset">Default settings</button></div>' +
    '  <div class="s2d-stats" id="op-stat">Press Race.</div></div>';
  var plot = app.querySelector("#op-plot"), loss = app.querySelector("#op-loss"), card = app.querySelector("#op-card"), frame = app.querySelector("#op-frame");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); parent.appendChild(e); return e; }
  function txt(x, y, s, at, parent) { var t = el("text", Object.assign({ x: x, y: y }, at || {}), parent); t.textContent = s; return t; }
  function clear(s) { while (s.firstChild) s.removeChild(s.firstChild); }

  /* ---------- drawing ---------- */
  var W = 420, geo = null, bgCache = {};
  function geometry(S) {
    var d = S.dom, H = Math.round(W * (d[3] - d[2]) / (d[1] - d[0])), l = 0, t = 0;
    return { S: S, H: H, X: function (x) { return l + (x - d[0]) / (d[1] - d[0]) * W; }, Y: function (y) { return t + (d[3] - y) / (d[3] - d[2]) * H; },
      inv: function (px, py) { return [d[0] + px / W * (d[1] - d[0]), d[3] - py / H * (d[3] - d[2])]; } };
  }
  function levels(S) {
    if (S.name === SURF.plateau.name) return [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];
    if (S.name === SURF.banana.name) return [0.1, 0.3, 1, 2, 4, 8, 16, 32, 64];
    return [0.05, 0.2, 0.5, 1, 2, 3.5, 5, 7, 10, 14, 19];
  }
  function background(S, G) {
    var key = S.name;
    if (bgCache[key]) return bgCache[key];
    var N = 70, d = S.dom, nx = N, ny = Math.round(N * G.H / W), Z = [], c = document.createElement("canvas"), lv = levels(S), path = "";
    for (var j = 0; j <= ny; j++) { Z.push([]); for (var i = 0; i <= nx; i++) Z[j].push(S.f([d[0] + (d[1] - d[0]) * i / nx, d[3] - (d[3] - d[2]) * j / ny])); }
    c.width = nx; c.height = ny;
    var ctx = c.getContext("2d"), img = ctx.createImageData(nx, ny), top = lv[lv.length - 1];
    for (j = 0; j < ny; j++) for (i = 0; i < nx; i++) {
      var z = Math.min(1, Math.log1p(Z[j][i] * 10) / Math.log1p(top * 10)), q = 4 * (j * nx + i);
      img.data[q] = Math.round(250 - 22 * z); img.data[q + 1] = Math.round(251 - 14 * z); img.data[q + 2] = Math.round(253 - 2 * z); img.data[q + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    function P(i, j) { return (i / nx * W).toFixed(1) + "," + (j / ny * G.H).toFixed(1); }
    lv.forEach(function (L) {
      for (var j2 = 0; j2 < ny; j2++) for (var i2 = 0; i2 < nx; i2++) {
        var a = Z[j2][i2] - L, b = Z[j2][i2 + 1] - L, cc = Z[j2 + 1][i2 + 1] - L, dd = Z[j2 + 1][i2] - L, e = [];
        if ((a > 0) !== (b > 0)) e.push(P(i2 + a / (a - b), j2));
        if ((b > 0) !== (cc > 0)) e.push(P(i2 + 1, j2 + b / (b - cc)));
        if ((dd > 0) !== (cc > 0)) e.push(P(i2 + dd / (dd - cc), j2 + 1));
        if ((a > 0) !== (dd > 0)) e.push(P(i2, j2 + a / (a - dd)));
        if (e.length >= 2) path += "M" + e[0] + "L" + e[1];
        if (e.length === 4) path += "M" + e[2] + "L" + e[3];
      }
    });
    return (bgCache[key] = { url: c.toDataURL(), path: path });
  }
  function drawPlane(sh) {
    var S = sh.S || SURF.valley; geo = geometry(S);
    clear(plot); plot.setAttribute("viewBox", "0 0 " + W + " " + geo.H);
    var bg = background(S, geo);
    el("image", { href: bg.url, x: 0, y: 0, width: W, height: geo.H, preserveAspectRatio: "none" }, plot);
    el("path", { d: bg.path, fill: "none", stroke: "#9aa5b1", "stroke-width": 0.8, opacity: 0.8 }, plot);
    var d = S.dom;
    el("line", { x1: 0, x2: W, y1: geo.Y(0), y2: geo.Y(0), stroke: "#cbd2d9" }, plot); el("line", { x1: geo.X(0), x2: geo.X(0), y1: 0, y2: geo.H, stroke: "#cbd2d9" }, plot);
    for (var x = Math.ceil(d[0]); x <= d[1]; x++) if (x) txt(geo.X(x), geo.Y(0) + 12, x, { "text-anchor": "middle", "font-size": 9.5, fill: MUTED }, plot);
    for (var y = Math.ceil(d[2]); y <= d[3]; y++) if (y) txt(geo.X(0) + 4, geo.Y(y) + 3, y, { "font-size": 9.5, fill: MUTED }, plot);
    var mn = S.name === SURF.banana.name ? [1, 1] : [0, 0];
    el("path", { d: "M" + (geo.X(mn[0]) - 6) + "," + geo.Y(mn[1]) + "h12M" + geo.X(mn[0]) + "," + (geo.Y(mn[1]) - 6) + "v12", stroke: INK, "stroke-width": 1.6 }, plot);
    (sh.arrows || []).forEach(function (a) {
      el("line", { x1: geo.X(a.from[0]), y1: geo.Y(a.from[1]), x2: geo.X(a.to[0]), y2: geo.Y(a.to[1]), stroke: a.col, "stroke-width": 2.2, "marker-end": "url(#op-ah-" + a.col.slice(1) + ")" }, plot);
      var defs = el("defs", {}, plot), mk = el("marker", { id: "op-ah-" + a.col.slice(1), viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, defs);
      el("path", { d: "M0,0L10,5L0,10z", fill: a.col }, mk);
      if (a.label) txt(geo.X(a.to[0]) + (a.dx || 6), geo.Y(a.to[1]) + (a.dy || -6), a.label, { "font-size": 11.5, "font-weight": 700, fill: a.col, class: "op-lab" }, plot);
    });
    var gs = el("g", { id: "op-paths" }, plot);
    (sh.paths || []).forEach(function (R, q) {
      var g = el("g", { "data-path": q }, gs);
      el("polyline", { points: "", fill: "none", stroke: R.col, "stroke-width": R.w || 1.8, opacity: R.op || 1 }, g);
      R.svg = g;
    });
    txt(geo.X(S.start[0]), geo.Y(S.start[1]) - 8, sh.startLabel || "start", { "text-anchor": "middle", "font-size": 11, fill: INK, class: "op-lab" }, plot);
    if (sh.title) txt(W / 2, 16, sh.title, { "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: INK, class: "op-lab" }, plot);
  }
  function setProgress(sh, k) {             // draw every path up to step k
    (sh.paths || []).forEach(function (R) {
      var n = Math.min(k, R.pts.length - 1), pts = [], dots = R.svg.querySelectorAll("circle");
      for (var i = 0; i <= n; i++) { var x = geo.X(R.pts[i][0]), y = geo.Y(R.pts[i][1]); if (Math.abs(x) > 5000 || Math.abs(y) > 5000) break; pts.push(x.toFixed(1) + "," + y.toFixed(1)); }
      R.svg.querySelector("polyline").setAttribute("points", pts.join(" "));
      dots.forEach(function (d) { d.remove(); });
      var showDots = R.dots == null ? R.pts.length <= 61 : R.dots;
      pts.forEach(function (pp, i) { if (!showDots && i !== pts.length - 1) return; var c = pp.split(","); el("circle", { cx: c[0], cy: c[1], r: i === pts.length - 1 ? 3.8 : 2.1, fill: R.col, stroke: i === pts.length - 1 ? "#fff" : "none", "stroke-width": 1.2, opacity: R.op || 1 }, R.svg); });
    });
    drawLoss(sh, k);
  }
  function drawLoss(sh, k) {
    clear(loss); var runs = (sh.paths || []).filter(function (R) { return R.fs && !R.noLoss; });
    if (!runs.length || sh.noLoss) { loss.style.display = "none"; return; } loss.style.display = "";
    var n = Math.max.apply(null, runs.map(function (R) { return R.fs.length - 1; })), lo = sh.lossLo == null ? -14 : sh.lossLo, hi = sh.lossHi == null ? 2 : sh.lossHi;
    var l = 46, r = 412, t = 10, b = 168, X = function (i) { return l + i / n * (r - l); }, Y = function (v) { return b - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (b - t); };
    el("rect", { x: l, y: t, width: r - l, height: b - t, fill: "#fcfcfd", stroke: "#cbd2d9" }, loss);
    var stepE = hi - lo > 12 ? 4 : (hi - lo > 6 ? 2 : 1);
    for (var e = hi; e >= lo; e -= stepE) {
      el("line", { x1: l, x2: r, y1: Y(e), y2: Y(e), stroke: "#eef0f2" }, loss);
      var tt = txt(l - 4, Y(e) + 3.5, e === 0 ? "1" : "10", { "text-anchor": "end", "font-size": 9.5, fill: MUTED }, loss);
      if (e !== 0) { tt.setAttribute("x", l - 4 - 3.2 * String(e).length - 2); var sp = el("tspan", { dy: -4, "font-size": 7.5 }, tt); sp.textContent = e; }
    }
    [0, Math.round(n / 2), n].forEach(function (i) { txt(X(i), b + 13, i, { "text-anchor": "middle", "font-size": 10, fill: MUTED }, loss); });
    txt((l + r) / 2, 196, "step", { "text-anchor": "middle", "font-size": 11, fill: INK }, loss);
    txt(12, (t + b) / 2, "f (log scale)", { "text-anchor": "middle", "font-size": 11, fill: INK, transform: "rotate(-90 12 " + (t + b) / 2 + ")" }, loss);
    runs.forEach(function (R) {
      var d = "", m = Math.min(k, R.fs.length - 1);
      for (var i = 0; i <= m; i++) { var v = R.fs[i]; if (!isFinite(v)) break; d += (i ? "L" : "M") + X(i).toFixed(1) + "," + Y(Math.log10(Math.max(v, 1e-300))).toFixed(1); }
      el("path", { d: d, fill: "none", stroke: R.col, "stroke-width": 1.8, opacity: R.op || 1 }, loss);
    });
  }
  var anim = null;
  function animate(sh) {
    if (anim) cancelAnimationFrame(anim); anim = null;
    var n = Math.max.apply(null, (sh.paths || []).map(function (R) { return R.pts.length - 1; }).concat([0]));
    if (!sh.animate || n === 0) { setProgress(sh, n); return; }
    var t0 = performance.now(), dur = Math.min(6000, 90 * n + 600);
    function tick(now) { var k = Math.min(n, Math.floor((now - t0) / (dur - 400) * n)); setProgress(sh, k); if (k < n) anim = requestAnimationFrame(tick); }
    anim = requestAnimationFrame(tick);
  }
  function draw(sh) {
    var pb = app.querySelector("#op-plotbox");
    frame.style.display = sh.frame ? "block" : "none";
    if (sh.frame) { pb.classList.add("op-frameonly"); if (frame.getAttribute("data-src") !== sh.frame) { frame.innerHTML = '<iframe title="Why Momentum Really Works, opening figure (Goh, Distill 2017)" src="' + sh.frame + '" loading="lazy"></iframe>'; frame.setAttribute("data-src", sh.frame); } }
    else pb.classList.remove("op-frameonly");
    if (!sh.frame) { drawPlane(sh); animate(sh); }
    app.querySelector("#op-legend").innerHTML = (sh.legend || []).map(function (q) { return '<span><i style="background:' + q[0] + '"></i>' + q[1] + "</span>"; }).join("");
  }

  /* ---------- the steps ---------- */
  var betaPick = 0.5;
  function P(S, o, lr, n, extra) { var R = run(S, o.key, lr == null ? o.lr : lr, n, extra); R.col = o.col; return R; }
  function getSteps() {
    var V = SURF.valley, st = [], gd = P(V, OPT[0], null, 40), mom = P(V, OPT[1], null, 40), rms = P(V, OPT[2], null, 40), adam = P(V, OPT[3], null, 40);
    var g0 = V.g(START), LEG = OPT.map(function (o) { return [o.col, o.label]; });
    var deg = Math.acos((-g0[0] * -START[0] + -g0[1] * -START[1]) / (Math.hypot(g0[0], g0[1]) * Math.hypot(START[0], START[1]))) * 180 / Math.PI;
    // ---------------- 1 · the valley ----------------
    st.push({ phase: "v", title: "A long, narrow valley",
      text: "Every optimizer in this experiment is tested on the same two-parameter surface first: $f(x_1, x_2) = 0.1x_1^2 + 2x_2^2$, a valley 20 times steeper across than along (the curvatures are 0.2 and 4). Start at $(-5, -2)$, where $f = 10.5$. The gradient there is $(-1, -8)$, so the downhill direction $-\\nabla f$ (grey) points mostly <b>across</b> the valley: it misses the direction to the minimum (black) by " + f(deg, 0) + "°. Real loss surfaces have many such directions, and the remedies below are what modern optimizers are made of.",
      tex: ["f(\\boldsymbol\\theta) = 0.1\\,x_1^2 + 2\\,x_2^2, \\qquad \\nabla f = (0.2\\,x_1,\\ 4\\,x_2)", "\\nabla f(-5, -2) = (-1,\\ -8), \\qquad f(-5, -2) = 2.5 + 8 = 10.5"],
      show: { S: V, arrows: [{ from: START, to: [START[0] + 0.45 * 1, START[1] + 0.45 * 8], col: "#52606d", label: "−∇f", dx: 8, dy: 4 }, { from: START, to: [-0.15, -0.06], col: INK, label: "to the minimum", dx: -60, dy: 16 }], legend: [["#52606d", "−∇f (scaled)"], [INK, "direction to the minimum"]] } });
    st.push({ phase: "v", title: "One step of gradient descent",
      text: "Gradient descent steps against the gradient: with learning rate $\\eta = 0.4$ the first step goes from $(-5, -2)$ to $" + vec(gd.pts[1]) + "$. Because the valley's axes are the coordinate axes, each coordinate is simply multiplied by a fixed factor every step: $x_1$ by $1 - 0.4 \\cdot 0.2 = 0.92$ (a crawl along the valley) and $x_2$ by $1 - 0.4 \\cdot 4 = -0.6$ (overshooting to the other side and back).",
      tex: ["\\boldsymbol\\theta_{t+1} = \\boldsymbol\\theta_t - \\eta\\,\\nabla f(\\boldsymbol\\theta_t)", "(-5, -2) - 0.4\\,(-1, -8) = " + vec(gd.pts[1]), "x_1 \\leftarrow (1 - 0.2\\eta)\\,x_1 = 0.92\\,x_1, \\qquad x_2 \\leftarrow (1 - 4\\eta)\\,x_2 = -0.6\\,x_2"],
      html: tbl(["t", "θ", "∇f(θ)", "f(θ)"], gd.log.slice(0, 4).map(function (L, i) { return [i, "(" + f(L.p[0], 3) + ", " + f(L.p[1], 3) + ")", "(" + f(L.g[0], 3) + ", " + f(L.g[1], 3) + ")", f(gd.fs[i], 4)]; })),
      show: { S: V, paths: [Object.assign(gd, { pts: gd.pts.slice(0, 4), fs: gd.fs.slice(0, 4) })], noLoss: true, legend: [LEG[0]] } });
    var gdFull = P(V, OPT[0], null, 40), gd300 = run(V, "gd", 0.4, 400), gdBest = run(V, "gd", EGD, 400);
    st.push({ phase: "v", title: "40 steps, and the speed limit",
      text: "After 40 steps gradient descent has $f = " + sciTex(gdFull.fs[40]) + "$: the zigzag across the valley has died out, but the crawl along it continues. A larger learning rate would help along the valley, but across it the factor $1 - 4\\eta$ must stay between −1 and 1, so $\\eta < 0.5$: the steep direction sets the speed limit for the flat one. The best compromise, $\\eta = 2/(0.2 + 4) = " + f(EGD, 3) + "$, shrinks both directions by $\\frac{\\kappa - 1}{\\kappa + 1} = " + f((KAPPA - 1) / (KAPPA + 1), 3) + "$ per step, where $\\kappa = 4/0.2 = 20$ is the <b>condition number</b>; it still needs " + firstBelow(gdBest.fs, 1e-6) + " steps to reach $f < 10^{-6}$ (" + firstBelow(gd300.fs, 1e-6) + " with $\\eta = 0.4$).",
      tex: ["|1 - 4\\eta| < 1 \\iff 0 < \\eta < 0.5", "\\eta^\\star = \\frac{2}{\\lambda_{\\min} + \\lambda_{\\max}} = " + f(EGD, 4) + ", \\qquad \\text{factor } \\frac{\\kappa - 1}{\\kappa + 1} = \\frac{19}{21} = " + f(19 / 21, 4)],
      show: { S: V, paths: [gdFull], animate: true, legend: [LEG[0]] } });
    // ---------------- 2 · momentum ----------------
    st.push({ phase: "m", title: "Momentum by hand",
      text: "<b>Momentum</b> keeps a velocity $\\mathbf v$, a running sum of past gradients in which older ones fade by a factor $\\beta$ per step, and steps along it. With $\\eta = 0.4$ and $\\beta = 0.5$ the first step equals gradient descent's, because $\\mathbf v_1 = \\nabla f$. From the second step on, the history counts: $\\mathbf v_2 = 0.5\\,(-1, -8) + " + vec(mom.log[1].g, 3) + " = " + vec(mom.log[1].v, 3) + "$. Along the valley the two pushes point the same way and add up; across it they have opposite signs and largely cancel.",
      tex: ["\\mathbf v_t = \\beta\\,\\mathbf v_{t-1} + \\nabla f(\\boldsymbol\\theta_{t-1}), \\qquad \\boldsymbol\\theta_t = \\boldsymbol\\theta_{t-1} - \\eta\\,\\mathbf v_t", "\\boldsymbol\\theta_2 = " + vec(mom.pts[1]) + " - 0.4\\," + vec(mom.log[1].v, 3) + " = " + vec(mom.pts[2], 3)],
      html: tbl(["t", "θ", "∇f(θ)", "v (after the step)"], mom.log.slice(0, 4).map(function (L, i) { return [i, "(" + f(L.p[0], 3) + ", " + f(L.p[1], 3) + ")", "(" + f(L.g[0], 3) + ", " + f(L.g[1], 3) + ")", "(" + f(L.v[0], 3) + ", " + f(L.v[1], 3) + ")"]; })),
      show: { S: V, paths: [Object.assign({}, gd, { pts: gdFull.pts.slice(0, 5), fs: gdFull.fs.slice(0, 5), op: 0.4 }), Object.assign(mom, { pts: mom.pts.slice(0, 5), fs: mom.fs.slice(0, 5) })], noLoss: true, legend: [LEG[0], LEG[1]] } });
    var mom40 = P(V, OPT[1], null, 40);
    st.push({ phase: "m", title: "Pushes add up along, cancel across",
      text: "Run both for 40 steps. Momentum reaches $f = " + sciTex(mom40.fs[40]) + "$ against gradient descent's $" + sciTex(gdFull.fs[40]) + "$. Along the valley the gradient keeps its sign, so the velocity grows towards $\\nabla f/(1 - \\beta)$: the effective learning rate becomes $\\eta/(1-\\beta) = 0.8$, twice the speed limit of plain gradient descent. Across the valley the gradient changes sign at every step and the contributions cancel, so the step there does not grow. The heavy ball rolls along the valley floor.",
      tex: ["\\text{constant gradient } \\mathbf g: \\ \\ \\mathbf v_t = (1 + \\beta + \\dots + \\beta^{t-1})\\,\\mathbf g \\ \\to\\ \\frac{\\mathbf g}{1 - \\beta}", "\\text{effective rate } \\frac{\\eta}{1 - \\beta} = \\frac{0.4}{0.5} = 0.8"],
      show: { S: V, paths: [Object.assign({}, gdFull, { op: 0.45 }), mom40], animate: true, legend: [LEG[0], LEG[1]] } });
    var B = [0, 0.3, 0.5, 0.7, 0.9], cnt = B.map(function (b) { return firstBelow(run(V, "mom", 0.4, 400, { beta: b }).fs, 1e-6); }), mb = P(V, OPT[1], 0.4, 120, { beta: betaPick }), mopt = run(V, "mom", ESTAR, 400, { beta: BSTAR });
    st.push({ phase: "m", title: "How much momentum?",
      text: "Choose $\\beta$ with the buttons ($\\eta = 0.4$, 120 steps). The table counts the steps to reach $f < 10^{-6}$. Some momentum helps a lot, but with too much the ball carries so much speed that it overshoots the minimum again and again and spirals in. For a quadratic the best pair is known (Polyak): $\\beta^\\star = \\big(\\frac{\\sqrt\\kappa - 1}{\\sqrt\\kappa + 1}\\big)^2 = " + f(BSTAR, 3) + "$ with $\\eta^\\star = " + f(ESTAR, 3) + "$, which shrinks the error by $\\sqrt{\\beta^\\star} = " + f(Math.sqrt(BSTAR), 3) + "$ per step instead of 0.905, and needs " + firstBelow(mopt.fs, 1e-6) + " steps. On a real network the curvatures are unknown, so $\\beta = 0.9$ is the usual default, with a smaller learning rate.",
      tex: ["\\beta^\\star = \\left(\\frac{\\sqrt{20} - 1}{\\sqrt{20} + 1}\\right)^2 = " + f(BSTAR, 4) + ", \\qquad \\eta^\\star = \\frac{4}{(\\sqrt{0.2} + \\sqrt{4})^2} = " + f(ESTAR, 4)],
      html: tbl(["β", "steps to f < 10⁻⁶"], B.map(function (b, i) { return [f(b, 2), cnt[i] < 0 ? "more than 400" : cnt[i]]; })) +
        '<div class="op-btns">β: ' + B.map(function (b) { return '<button type="button" data-beta="' + b + '"' + (b === betaPick ? ' class="on"' : "") + ">" + b + "</button>"; }).join("") + "</div>",
      show: { S: V, paths: [Object.assign(mb, { dots: false })], animate: true, lossLo: -16, legend: [[OPT[1].col, "momentum, β = " + betaPick]] } });
    st.push({ phase: "m", title: "Goh's interactive figure",
      text: "Gabriel Goh's article <i>Why Momentum Really Works</i> (Distill, 2017) opens with this figure: gradient descent with momentum on a different ill-conditioned problem, with sliders for the step size α (our $\\eta$) and the momentum β. Start with β = 0, then raise it slowly: the path first straightens and speeds up, then begins to oscillate. Find the β where it reaches the minimum fastest. The article derives the best values for any quadratic and explains the spiralling with the eigenvalues of each direction.",
      tex: ["\\text{Goh's notation: } \\ z^{k+1} = \\beta z^k + \\nabla f(w^k), \\quad w^{k+1} = w^k - \\alpha z^{k+1}"],
      html: '<p class="op-note"><a href="../distill-momentum/index.html" target="_blank" rel="noopener">Open the figure on its own page</a> · <a href="https://distill.pub/2017/momentum/" target="_blank" rel="noopener">read the article</a> (CC BY 4.0).</p>',
      show: { frame: "../distill-momentum/index.html#alpha=0.003&beta=0.0" } });
    // ---------------- 3 · per-coordinate steps ----------------
    var r1 = rms.log[0];
    st.push({ phase: "a", title: "RMSProp: a step size for every coordinate",
      text: "Momentum still uses one learning rate for all coordinates. <b>RMSProp</b> keeps a running average $\\mathbf s$ of the <b>squared</b> gradient of each coordinate ($\\gamma = 0.9$) and divides each coordinate's step by $\\sqrt{s}$: coordinates with large gradients get smaller steps and vice versa. At the start, $\\mathbf s_1 = 0.1\\,(1, 64) = (0.1, 6.4)$, so both coordinates move by exactly $0.3/\\sqrt{0.1} = " + f(0.3 / Math.sqrt(0.1), 4) + "$, although their gradients differ by a factor 8. The table shows the effective learning rate $\\eta/\\sqrt{s}$ of each coordinate: the flat $x_1$ direction gets a much larger one than the steep $x_2$ direction.",
      tex: ["\\mathbf s_t = \\gamma\\,\\mathbf s_{t-1} + (1 - \\gamma)\\,\\mathbf g_t^2, \\qquad \\theta_{t,k} = \\theta_{t-1,k} - \\frac{\\eta}{\\sqrt{s_{t,k}} + \\epsilon}\\, g_{t,k}", "\\text{step 1: } \\frac{0.3}{\\sqrt{0.1 \\cdot 1}}\\cdot 1 = \\frac{0.3}{\\sqrt{0.1 \\cdot 64}}\\cdot 8 = " + f(0.3 / Math.sqrt(0.1), 4)],
      html: tbl(["t", "θ", "s", "η/√s (x₁, x₂)"], rms.log.slice(0, 5).map(function (L, i) { return [i, "(" + f(L.p[0], 3) + ", " + f(L.p[1], 3) + ")", "(" + f(L.s[0], 4) + ", " + f(L.s[1], 3) + ")", "(" + f(0.3 / Math.sqrt(L.s[0]), 3) + ", " + f(0.3 / Math.sqrt(L.s[1]), 3) + ")"]; })),
      show: { S: V, paths: [Object.assign({}, rms, { pts: rms.pts.slice(0, 6), fs: rms.fs.slice(0, 6) })], noLoss: true, legend: [LEG[2]] } });
    st.push({ phase: "a", title: "RMSProp in the valley",
      text: "Over 40 steps RMSProp reaches $f = " + sciTex(rms.fs[40]) + "$, the best of the four on this surface. Dividing by $\\sqrt{s}$ undoes the difference in steepness between the two coordinates, so the valley looks almost round to it. Note the assumption: the steep and the flat directions are the coordinate axes. Part 4 turns the valley by 45° to see what happens when they are not.",
      tex: ["\\text{after 40 steps: } f = " + sciTex(rms.fs[40])],
      show: { S: V, paths: [Object.assign({}, gdFull, { op: 0.4 }), rms], animate: true, legend: [LEG[0], LEG[2]] } });
    var BT = biasTable([1, 2, 5, 12, 20, 50, 100, 1000]);
    st.push({ phase: "a", title: "Adam, and why it needs a bias correction",
      text: "<b>Adam</b> combines both ideas: a momentum-like average $\\mathbf m$ of the gradients ($\\beta_1 = 0.9$) and RMSProp's average $\\mathbf s$ of their squares ($\\beta_2 = 0.999$), both started at 0. Unrolling the recursion shows the problem: for a constant gradient $g$, $m_t = (1 - \\beta_1^t)\\,g$ and $s_t = (1 - \\beta_2^t)\\,g^2$, so both are far too small at first. Their ratio is not: $m_1/\\sqrt{s_1} = 0.1/\\sqrt{0.001} = 3.16$, so the first step would be more than three times the learning rate. Worse, $m$ catches up after a few dozen steps while $s$, with $\\beta_2$ so close to 1, takes about a thousand: the table shows the ratio growing to 6.57 at step 12 and still 3.24 at step 100. Dividing by $1 - \\beta^t$ removes the bias exactly, and then the first step is exactly $\\eta$ in every coordinate.",
      tex: ["m_t = (1 - \\beta_1)\\sum_{i=1}^{t} \\beta_1^{\\,t-i} g_i", "\\overset{g_i = g}{=}\\ (1 - \\beta_1)\\,\\frac{1 - \\beta_1^t}{1 - \\beta_1}\\,g = (1 - \\beta_1^t)\\,g", "\\hat m_t = \\frac{m_t}{1 - \\beta_1^t}, \\quad \\hat s_t = \\frac{s_t}{1 - \\beta_2^t}", "\\theta_t = \\theta_{t-1} - \\eta\\,\\frac{\\hat m_t}{\\sqrt{\\hat s_t} + \\epsilon}", "t = 1: \\ \\hat m_1 = g, \\ \\hat s_1 = g^2 \\ \\Rightarrow\\ \\text{step} = \\eta\\,\\operatorname{sign}(g)"],
      html: tbl(["t", "1 − β₁ᵗ", "1 − β₂ᵗ", "uncorrected m/√s for constant g"], BT.map(function (r) { return [r.t, f(r.c1, 4), f(r.c2, 5), f(r.ratio, 3) + " g/|g|"]; })),
      show: { S: V, paths: [Object.assign({}, adam, { pts: adam.pts.slice(0, 6), fs: adam.fs.slice(0, 6) })], noLoss: true, legend: [LEG[3]] } });
    st.push({ phase: "a", title: "Adam in the valley",
      text: "With $\\eta = 0.3$ Adam's first step goes from $(-5, -2)$ to $" + vec(adam.pts[1]) + "$: exactly 0.3 in each coordinate, as derived. Its steps stay roughly $\\eta$ in size whatever the size of the gradient. That is what makes it robust, but it also means that near the minimum, where the gradient is tiny, Adam does not slow down by itself: after 40 steps it has $f = " + sciTex(adam.fs[40]) + "$ and is still hopping around the minimum. With Adam the learning rate is usually lowered during training (E4.6).",
      tex: ["\\theta_1 = (-5, -2) - 0.3\\,\\big(\\operatorname{sign}(-1),\\ \\operatorname{sign}(-8)\\big) = " + vec(adam.pts[1])],
      show: { S: V, paths: [Object.assign({}, gdFull, { op: 0.4 }), adam], animate: true, legend: [LEG[0], LEG[3]] } });
    // ---------------- 4 · the race ----------------
    function race(S, n, title) { return OPT.map(function (o) { var R = P(S, o, null, n); R.label = o.label; return R; }); }
    function raceTable(R, n, tol) { return tbl(["", "η", "f after " + n, "f < " + tol.label + " at"], R.map(function (r, i) { var k = firstBelow(r.fs, tol.v); return ['<span style="color:' + r.col + '">●</span> ' + ["GD", "momentum", "RMSProp", "Adam"][i], OPT[i].lr, sciHtml(r.fs[n]), k < 0 ? "–" : k]; })); }
    var RV = race(V, 40), SR = SURF.rotated, RR = race(SR, 40), SP = SURF.plateau, RP = race(SP, 100);
    st.push({ phase: "r", title: "The race: the valley",
      text: "All four from the same start with the settings used so far (momentum with β = 0.5). On this valley RMSProp wins, momentum is second, and Adam, with its fixed-size steps, is last at the end of 40 steps. Keep the numbers in mind: the next two surfaces change the order.",
      tex: ["f(\\boldsymbol\\theta) = 0.1\\,x_1^2 + 2\\,x_2^2"],
      html: raceTable(RV, 40, { v: 1e-6, label: "10⁻⁶" }),
      show: { S: V, paths: RV, animate: true, legend: LEG } });
    st.push({ phase: "r", title: "The same valley, turned by 45°",
      text: "Now the identical valley, rotated by 45°, with the start rotated along with it: the same function seen from a different angle. Gradient descent and momentum do not care: their steps rotate with the surface, and their numbers are exactly the same as before. RMSProp and Adam do care, because they scale each <b>coordinate</b> separately, and now the steep and flat directions are diagonal mixtures of both coordinates. RMSProp falls from first place to " + sciHtml(RR[2].fs[40]) + ", and momentum wins. In a neural network the steep directions are rarely aligned with single weights, so this is not an exotic case.",
      tex: ["f(\\boldsymbol\\theta) = 0.1\\,a^2 + 2\\,b^2, \\qquad a = \\tfrac{x_1 + x_2}{\\sqrt 2}, \\ \\ b = \\tfrac{x_2 - x_1}{\\sqrt 2}"],
      html: raceTable(RR, 40, { v: 1e-6, label: "10⁻⁶" }),
      show: { S: SR, paths: RR, animate: true, legend: LEG } });
    st.push({ phase: "r", title: "A plateau",
      text: "Last, a surface whose far parts are almost flat: $f = 1 - e^{-q/3}$ with the valley's $q = 0.1x_1^2 + 2x_2^2$. At the start the gradient is about 100 times smaller than in the valley (0.081 against 8.06). Gradient descent and momentum take tiny steps because the gradient is tiny, and RMSProp, without momentum, stalls in a zigzag near the bottom. Adam's normalised steps do not shrink with the gradient, and its momentum term lets it settle: it is the only one below $10^{-3}$ within 60 steps. Each optimizer wins somewhere; Adam is the popular default because it is rarely bad, not because it always wins.",
      tex: ["f = 1 - e^{-q/3}, \\quad \\nabla f = \\tfrac13\\,e^{-q/3}\\,\\nabla q, \\qquad |\\nabla f(-5, -2)| = " + f(Math.hypot.apply(null, SP.g(START)), 4)],
      html: raceTable(RP, 100, { v: 1e-3, label: "10⁻³" }),
      show: { S: SP, paths: RP, animate: true, lossLo: -8, lossHi: 0, legend: LEG } });
    st.push({ phase: "r", title: "Choosing an optimizer",
      text: "In practice: Adam (or AdamW) with $\\eta \\approx 10^{-3}$ is the usual first choice, especially for transformers and for networks whose parameters have very different scales; SGD with momentum 0.9 and a learning-rate schedule (E4.6) is still common for convolutional networks and often generalises as well or better. <b>AdamW</b> differs from Adam with weight decay in one place: it subtracts $\\eta\\lambda\\boldsymbol\\theta$ directly instead of adding $\\lambda\\boldsymbol\\theta$ to the gradient before the division by $\\sqrt{\\hat s}$. Under <i>Race it yourself</i> you can try the four optimizers on each surface, and on a curved banana-shaped valley, with your own settings.",
      tex: ["\\text{Adam + L2: } \\ \\mathbf g_t = \\nabla f + \\lambda\\boldsymbol\\theta", "\\text{AdamW: } \\ \\boldsymbol\\theta_t = \\boldsymbol\\theta_{t-1} - \\eta\\Big(\\frac{\\hat{\\mathbf m}_t}{\\sqrt{\\hat{\\mathbf s}_t} + \\epsilon} + \\lambda\\,\\boldsymbol\\theta_{t-1}\\Big)"],
      html: '<pre class="op-code">torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)\ntorch.optim.RMSprop(model.parameters(), lr=0.01)\ntorch.optim.Adam(model.parameters(), lr=1e-3)\ntorch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)</pre>',
      show: { S: V, paths: RV, legend: LEG } });
    return st;
  }

  /* ---------- "Race it yourself" ---------- */
  var T = { surf: "valley", n: 40, beta: 0.5, lr: OPT.map(function (o) { return o.lr; }), p0: null };
  if (SURF[hash.surface]) T.surf = hash.surface;
  var lrsBox = app.querySelector("#op-lrs");
  lrsBox.innerHTML = OPT.map(function (o, i) { return '<div class="s2d-row s2d-ctrl"><span class="s2d-label" style="color:' + o.col + '">' + o.label + ' η</span><input type="range" data-lr="' + i + '" min="-3" max="0.3" step="0.05"><span class="s2d-val" data-lrv="' + i + '"></span></div>'; }).join("");
  function syncT() {
    app.querySelector("#op-surf").value = T.surf; app.querySelector("#op-n").value = T.n;
    app.querySelector("#op-beta").value = T.beta; app.querySelector("#op-betav").textContent = f(T.beta, 2);
    OPT.forEach(function (o, i) { lrsBox.querySelector('[data-lr="' + i + '"]').value = Math.log10(T.lr[i]); lrsBox.querySelector('[data-lrv="' + i + '"]').textContent = f(T.lr[i], T.lr[i] < 0.01 ? 4 : 3); });
  }
  var own = false;
  function doRace() {
    var S = Object.assign({}, SURF[T.surf]); if (T.p0) S.start = T.p0;
    var R = OPT.map(function (o, i) { var r = run(S, o.key, T.lr[i], T.n, { beta: T.beta }); r.col = o.col; r.dots = T.n <= 60; return r; });
    var tol = T.surf === "plateau" ? 1e-3 : 1e-6;
    own = true; stepperShow({ S: S, paths: R, animate: true, startLabel: "start", lossLo: T.surf === "plateau" ? -8 : -14, lossHi: T.surf === "banana" ? 2 : (T.surf === "plateau" ? 0 : 2), legend: OPT.map(function (o) { return [o.col, o.label]; }), title: "your race: " + S.name });
    app.querySelector("#op-stat").innerHTML = "Surface: " + S.name + ", start (" + f(S.start[0], 2) + ", " + f(S.start[1], 2) + "), " + T.n + " steps, momentum β = " + f(T.beta, 2) + ".<br>" +
      R.map(function (r, i) { var k = firstBelow(r.fs, tol); return '<span style="color:' + OPT[i].col + '">●</span> ' + OPT[i].label + " (η = " + f(T.lr[i], 4) + "): f = <b>" + sciHtml(r.fs[r.fs.length - 1]) + "</b>" + (isFinite(r.fs[r.fs.length - 1]) ? (k < 0 ? "" : ", below " + (tol === 1e-3 ? "10<sup>−3</sup>" : "10<sup>−6</sup>") + " at step " + k) : " (the steps blew up)"); }).join("<br>");
  }
  function stepperShow(sh) { show = sh; draw(sh); }
  app.querySelector("#op-surf").addEventListener("change", function () { T.surf = this.value; T.p0 = null; });
  app.querySelector("#op-n").addEventListener("change", function () { T.n = parseInt(this.value, 10); });
  app.querySelector("#op-beta").addEventListener("input", function () { T.beta = parseFloat(this.value); syncT(); });
  lrsBox.addEventListener("input", function (ev) { var i = ev.target.getAttribute("data-lr"); if (i == null) return; T.lr[+i] = +Math.pow(10, parseFloat(ev.target.value)).toPrecision(2); syncT(); });
  app.querySelector("#op-race").addEventListener("click", doRace);
  app.querySelector("#op-reset").addEventListener("click", function () { T.lr = OPT.map(function (o) { return o.lr; }); T.beta = 0.5; T.n = 40; T.p0 = null; syncT(); });
  plot.addEventListener("click", function (ev) {
    if (!own || !geo) return;
    var r = plot.getBoundingClientRect(), p = geo.inv((ev.clientX - r.left) / r.width * W, (ev.clientY - r.top) / r.height * geo.H);
    T.p0 = [+p[0].toFixed(2), +p[1].toFixed(2)]; doRace();
  });
  card.addEventListener("click", function (ev) { var b = ev.target.closest("[data-beta]"); if (b) { betaPick = parseFloat(b.getAttribute("data-beta")); stepper.refresh(); } });

  var show = {};
  var stepper = Stepper({
    bar: app.querySelector("#op-bar"), card: card,
    phases: [{ key: "v", label: "1 · The valley" }, { key: "m", label: "2 · Momentum" }, { key: "a", label: "3 · RMSProp & Adam" }, { key: "r", label: "4 · The race" }],
    getSteps: getSteps,
    onStep: function (i, s) { own = false; show = s.show || {}; draw(show); },
    playMs: 7000,
  });
  syncT();
  window.OptimApi = { SURF: SURF, OPT: OPT, run: run, firstBelow: firstBelow, biasTable: biasTable, BSTAR: BSTAR, ESTAR: ESTAR, EGD: EGD, steps: function () { return getSteps(); }, stepper: function () { return stepper; } };
}
