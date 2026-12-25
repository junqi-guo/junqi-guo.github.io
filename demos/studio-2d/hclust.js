/* Agglomerative (hierarchical) clustering with a linked dendrogram. Self-written for the Hands-on AI & STEM
 * Teaching Studio. Licence: MIT.
 * Works with mouse and touch, needs no keyboard, reads presets from the URL hash,
 * e.g. hclust.html#data=chain&link=single&k=2
 *
 * Linkage distances between clusters A and B (Euclidean distance d between points), as in SciPy's
 * scipy.cluster.hierarchy.linkage:
 *   single   = min d(a, b)        complete = max d(a, b)        average = mean d(a, b)
 *   ward     = sqrt(2 |A||B| / (|A| + |B|)) · ‖mean(A) − mean(B)‖ (updated with the Lance–Williams formula)
 */
(function () {
  "use strict";
  var SIZE = 500, DH = 250;

  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0; var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function r2(v) { return Math.round(v * 100) / 100; }
  function blob(r, X, n, cx, cy, s) { for (var i = 0; i < n; i++) X.push([r2(cx + s * gauss(r)), r2(cy + s * gauss(r))]); }
  var PRESETS = {
    blobs: { label: "Three groups", make: function (r, X) { blob(r, X, 12, -2.5, 2, 0.6); blob(r, X, 12, 2.4, 2.2, 0.6); blob(r, X, 12, 0, -2.4, 0.7); } },
    chain: { label: "Two curved bands", make: function (r, X) { for (var i = 0; i < 22; i++) { var t = Math.PI * i / 21; X.push([r2(-1 + 2.6 * Math.cos(t) + 0.12 * gauss(r)), r2(-0.4 + 2.6 * Math.sin(t) + 0.12 * gauss(r))]); X.push([r2(1 - 2.6 * Math.cos(t) + 0.12 * gauss(r)), r2(0.4 - 2.6 * Math.sin(t) + 0.12 * gauss(r))]); } } },
    bridge: { label: "Two groups joined by a thin bridge", make: function (r, X) { blob(r, X, 14, -2.8, 0, 0.7); blob(r, X, 14, 2.8, 0, 0.7); for (var i = 0; i < 6; i++) X.push([r2(-1.5 + 3 * i / 5), r2(0.15 * gauss(r))]); } },
    sizes: { label: "One wide group, one tight group", make: function (r, X) { blob(r, X, 22, -1.6, 0.5, 1.3); blob(r, X, 10, 3, -2.5, 0.35); } },
    empty: { label: "Empty — add your own", make: function () {} },
  };
  var LINKS = { single: "Single (closest pair)", complete: "Complete (farthest pair)", average: "Average (mean of all pairs)", ward: "Ward (smallest increase in spread)" };

  /* ---------- clustering ---------- */
  // returns SciPy-style rows [a, b, height, size] (new cluster n + row index), plus the pair (or centroids) behind each merge
  function linkage(X, method) {
    var n = X.length, D = [], i, j;
    for (i = 0; i < n; i++) { D.push(new Float64Array(n)); for (j = 0; j < n; j++) D[i][j] = Math.hypot(X[i][0] - X[j][0], X[i][1] - X[j][1]); }
    var active = [], id = [], size = [], members = [], Z = [], why = [];
    for (i = 0; i < n; i++) { active.push(true); id.push(i); size.push(1); members.push([i]); }
    for (var step = 0; step < n - 1; step++) {
      var best = Infinity, bi = -1, bj = -1;
      for (i = 0; i < n; i++) if (active[i]) for (j = i + 1; j < n; j++) if (active[j] && D[i][j] < best) { best = D[i][j]; bi = i; bj = j; }
      var a = id[bi], b = id[bj], sa = size[bi], sb = size[bj];
      Z.push([Math.min(a, b), Math.max(a, b), best, sa + sb]);
      why.push(explain(X, members[bi], members[bj], method));
      for (var k = 0; k < n; k++) {
        if (!active[k] || k === bi || k === bj) continue;
        var dik = D[bi][k], djk = D[bj][k], v;
        if (method === "single") v = Math.min(dik, djk);
        else if (method === "complete") v = Math.max(dik, djk);
        else if (method === "average") v = (sa * dik + sb * djk) / (sa + sb);
        else { var sk = size[k], T = sa + sb + sk; v = Math.sqrt(Math.max(0, ((sa + sk) * dik * dik + (sb + sk) * djk * djk - sk * best * best) / T)); }
        D[bi][k] = D[k][bi] = v;
      }
      active[bj] = false; id[bi] = n + step; size[bi] = sa + sb; members[bi] = members[bi].concat(members[bj]); members[bj] = null;
    }
    return { Z: Z, why: why, n: n };
  }
  // the two points (or the two centroids) that set the merge height, for drawing
  function explain(X, A, B, method) {
    if (method === "single" || method === "complete") {
      var bd = method === "single" ? Infinity : -Infinity, p = null;
      A.forEach(function (a) { B.forEach(function (b) { var d = Math.hypot(X[a][0] - X[b][0], X[a][1] - X[b][1]); if (method === "single" ? d < bd : d > bd) { bd = d; p = [X[a], X[b]]; } }); });
      return p;
    }
    function mean(S) { var m = [0, 0]; S.forEach(function (i) { m[0] += X[i][0]; m[1] += X[i][1]; }); return [m[0] / S.length, m[1] / S.length]; }
    return [mean(A), mean(B)];
  }
  // labels 0..k−1 after undoing the last k − 1 merges (k clusters); label order = first appearance
  function cut(L, k) {
    var n = L.n, parent = [], i;
    for (i = 0; i < 2 * n - 1; i++) parent.push(i);
    function find(x) { while (parent[x] !== x) x = parent[x] = parent[parent[x]]; return x; }
    for (i = 0; i < n - Math.max(1, k); i++) { var z = L.Z[i]; parent[find(z[0])] = n + i; parent[find(z[1])] = n + i; }
    var map = {}, lab = [], c = 0;
    for (i = 0; i < n; i++) { var r = find(i); if (!(r in map)) map[r] = c++; lab.push(map[r]); }
    return lab;
  }
  // leaf order for the dendrogram (left child first, as SciPy's dendrogram with default settings)
  function leafOrder(L) {
    var n = L.n; if (n === 0) return []; if (n === 1) return [0];
    var out = [];
    (function walk(c) { if (c < n) { out.push(c); return; } var z = L.Z[c - n]; walk(z[0]); walk(z[1]); })(2 * n - 2);
    return out;
  }
  var API = { rng: rng, PRESETS: PRESETS, linkage: linkage, cut: cut, leafOrder: leafOrder };
  if (typeof module !== "undefined" && module.exports) { module.exports = API; return; }

  /* ---------- the page ---------- */
  function readHash() {
    var out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (!kv) return; var p = kv.split("="); out[decodeURIComponent(p[0])] = decodeURIComponent(p[1] || ""); });
    return out;
  }
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e;
  }
  var COLORS = ["#3a7fc1", "#d8574a", "#2f8f4e", "#8e5bb5", "#e08e1b", "#1aa3a3", "#c2448f", "#7a6a3a", "#5a6b7d", "#b0b82a"];
  function color(c) { return c < COLORS.length ? COLORS[c] : "hsl(" + (c * 47 % 360) + ",45%,52%)"; }

  window.HClustDemo = function () {
    var hash = readHash(), root = document.getElementById("app");
    var S = { X: [], history: [], link: LINKS[hash.link] ? hash.link : "single", k: Math.max(1, +hash.k || 3), L: null, timer: null, drag: -1 };

    var wrap = el("div", { "class": "s2d" }, root), left = el("div", { "class": "s2d-left" }, wrap);
    var canvas = el("canvas", { width: SIZE, height: SIZE, "class": "s2d-canvas", "aria-label": "Data plane: tap to add a point, drag a point to move it" }, left);
    el("div", { "class": "s2d-hint" }, left, "Tap to add a point; drag a point to move it. Colours = clusters at the current cut. Dashed line: what decided the most recent merge.");
    var dcan = el("canvas", { width: SIZE, height: DH, "class": "s2d-canvas hc-dendro", "aria-label": "Dendrogram: tap at a height to cut the tree there" }, left);
    el("div", { "class": "s2d-hint" }, left, "Dendrogram: each join is drawn at the height (distance) where the two clusters merged. Tap it to cut at that height.");
    var side = el("div", { "class": "s2d-side" }, wrap), ctx = canvas.getContext("2d"), dctx = dcan.getContext("2d");

    var rd = el("div", { "class": "s2d-row" }, side); el("label", { "class": "s2d-label", "for": "h-data" }, rd, "Data");
    var sel = el("select", { id: "h-data" }, rd);
    Object.keys(PRESETS).forEach(function (k) { el("option", { value: k }, sel, PRESETS[k].label); });
    sel.value = PRESETS[hash.data] ? hash.data : "blobs"; sel.addEventListener("change", function () { loadPreset(sel.value); });
    var rl = el("div", { "class": "s2d-row" }, side); el("label", { "class": "s2d-label", "for": "h-link" }, rl, "Linkage");
    var lsel = el("select", { id: "h-link" }, rl);
    Object.keys(LINKS).forEach(function (k) { el("option", { value: k }, lsel, LINKS[k]); });
    lsel.value = S.link; lsel.addEventListener("change", function () { S.link = lsel.value; recompute(); });
    var rk = el("div", { "class": "s2d-row s2d-ctrl" }, side); el("label", { "class": "s2d-label", "for": "h-k" }, rk, "Clusters");
    var kIn = el("input", { id: "h-k", type: "range", min: "1", max: "2", step: "1" }, rk), kVal = el("span", { "class": "s2d-val" }, rk);
    kIn.addEventListener("input", function () { stop(); S.k = +kIn.value; draw(); });
    var rp = el("div", { "class": "s2d-row" }, side);
    var bPlay = el("button", { type: "button" }, rp, "Play merges"), bM = el("button", { type: "button" }, rp, "One merge"), bS = el("button", { type: "button" }, rp, "Undo merge");
    bPlay.addEventListener("click", function () {
      if (S.timer) { stop(); return; } if (S.k <= 1) S.k = S.X.length; bPlay.textContent = "Pause";
      S.timer = setInterval(function () { if (S.k <= 1) { stop(); return; } S.k--; draw(); }, 280);
    });
    bM.addEventListener("click", function () { stop(); S.k = Math.max(1, S.k - 1); draw(); });
    bS.addEventListener("click", function () { stop(); S.k = Math.min(S.X.length, S.k + 1); draw(); });
    function stop() { if (S.timer) clearInterval(S.timer); S.timer = null; bPlay.textContent = "Play merges"; }
    var ar = el("div", { "class": "s2d-row" }, side);
    var bU = el("button", { type: "button" }, ar, "Undo"), bC = el("button", { type: "button" }, ar, "Clear all"), bR = el("button", { type: "button" }, ar, "Reset data");
    bU.addEventListener("click", function () { if (S.history.length) { S.X = S.history.pop(); recompute(); } });
    bC.addEventListener("click", function () { snapshot(); S.X = []; recompute(); });
    bR.addEventListener("click", function () { loadPreset(sel.value); });
    var stats = el("div", { "class": "s2d-stats", "aria-live": "polite" }, side);
    var panel = el("div", { "class": "s2d-panel" }, side);

    function snapshot() { S.history.push(S.X.map(function (p) { return p.slice(); })); if (S.history.length > 50) S.history.shift(); }
    function loadPreset(name) { stop(); var X = []; PRESETS[name].make(rng(23 + name.length * 5), X); S.X = X; S.history = []; recompute(); }
    function recompute() { S.L = linkage(S.X, S.link); kIn.max = String(Math.max(1, S.X.length)); S.k = Math.max(1, Math.min(S.k, S.X.length)); draw(); }
    function toPx(p) { return [(p[0] + 5) / 10 * SIZE, (5 - p[1]) / 10 * SIZE]; }
    function toWorld(e) { var r = canvas.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * 10 - 5, 5 - ((e.clientY - r.top) / r.height) * 10]; }

    function draw() {
      var L = S.L, n = S.X.length, k = Math.max(1, Math.min(S.k, n)), lab = n ? cut(L, k) : [], last = n - k - 1;
      kIn.value = String(k); kVal.textContent = String(k);
      ctx.fillStyle = "#fafafa"; ctx.fillRect(0, 0, SIZE, SIZE);
      ctx.strokeStyle = "rgba(0,0,0,0.12)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(SIZE / 2, 0); ctx.lineTo(SIZE / 2, SIZE); ctx.moveTo(0, SIZE / 2); ctx.lineTo(SIZE, SIZE / 2); ctx.stroke();
      if (last >= 0 && L.why[last]) {
        var w = L.why[last], a = toPx(w[0]), b = toPx(w[1]);
        ctx.strokeStyle = "#111"; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]);
        if (S.link === "average" || S.link === "ward") [a, b].forEach(function (q) { ctx.beginPath(); ctx.moveTo(q[0] - 6, q[1] - 6); ctx.lineTo(q[0] + 6, q[1] + 6); ctx.moveTo(q[0] + 6, q[1] - 6); ctx.lineTo(q[0] - 6, q[1] + 6); ctx.stroke(); });
      }
      S.X.forEach(function (p, i) { var q = toPx(p); ctx.beginPath(); ctx.arc(q[0], q[1], i === S.drag ? 7 : 5.5, 0, 2 * Math.PI); ctx.fillStyle = color(lab[i]); ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = "#1f2933"; ctx.stroke(); });
      drawDendro(L, lab, k);
      if (n < 2) { stats.innerHTML = "Add at least two points."; panel.textContent = ""; return; }
      var hk = k > 1 ? L.Z[n - k][2] : null, hprev = n - k - 1 >= 0 ? L.Z[n - k - 1][2] : 0;
      var sizes = []; lab.forEach(function (c) { sizes[c] = (sizes[c] || 0) + 1; });
      stats.innerHTML = "Points: <b>" + n + "</b> &nbsp; Clusters: <b>" + k + "</b> &nbsp; Merges done: <b>" + (n - k) + "</b> of " + (n - 1) + "<br>" +
        (n - k > 0 ? "Most recent merge at height <b>" + hprev.toFixed(3) + "</b>" : "No merges yet: every point is its own cluster") +
        (k > 1 ? "; the next merge would happen at <b>" + hk.toFixed(3) + "</b>" : "") + "<br>" +
        (k <= 12 ? "Cluster sizes: " + sizes.map(function (s2, c) { return "<span style='color:" + color(c) + "'>●</span> " + s2; }).join(" &nbsp; ") :
         "Largest cluster: <b>" + Math.max.apply(null, sizes) + "</b> points; single points still on their own: <b>" + sizes.filter(function (s2) { return s2 === 1; }).length + "</b>");
      var gaps = []; for (var i = 1; i < n - 1; i++) gaps.push([L.Z[i][2] - L.Z[i - 1][2], n - i]);
      gaps.sort(function (p, q) { return q[0] - p[0]; });
      var lines = ["merge  joins              height   size"];
      for (var m = Math.max(0, n - 1 - 8); m < n - 1; m++) { var z = L.Z[m]; lines.push(String(m + 1).padStart(5) + "  " + (String(z[0]) + " + " + String(z[1])).padEnd(17) + "  " + z[2].toFixed(3).padStart(6) + "  " + String(z[3]).padStart(4)); }
      lines.push("(the last 8 merges; ids ≥ " + n + " are clusters made by earlier merges)");
      if (gaps.length) lines.push("\nLargest jump in height: before the merge that leaves " + (gaps[0][1] - 1) + " cluster" + (gaps[0][1] - 1 === 1 ? "" : "s") + " — cutting there keeps " + gaps[0][1] + ".");
      panel.textContent = lines.join("\n");
    }

    var dv = null;
    function drawDendro(L, lab, k) {
      dctx.fillStyle = "#fafafa"; dctx.fillRect(0, 0, SIZE, DH);
      var n = S.X.length; dv = null; if (n < 2) return;
      var order = leafOrder(L), pos = {}, H = L.Z[n - 2][2] || 1, top = 14, bot = DH - 18;
      order.forEach(function (leaf, i) { pos[leaf] = { x: 12 + (SIZE - 24) * (i + 0.5) / n, h: 0, c: lab[leaf] }; });
      function y(h) { return bot - (bot - top) * h / H; }
      dv = { y: y, H: H, top: top, bot: bot };
      for (var m = 0; m < n - 1; m++) {
        var z = L.Z[m], a = pos[z[0]], b = pos[z[1]], done = m < n - k, c = done && a.c === b.c ? a.c : -1;
        dctx.strokeStyle = c >= 0 ? color(c) : "#9aa5b1"; dctx.lineWidth = c >= 0 ? 2 : 1.3;
        dctx.beginPath(); dctx.moveTo(a.x, y(a.h)); dctx.lineTo(a.x, y(z[2])); dctx.lineTo(b.x, y(z[2])); dctx.lineTo(b.x, y(b.h)); dctx.stroke();
        pos[n + m] = { x: (a.x + b.x) / 2, h: z[2], c: c };
      }
      if (k > 1) { var hc = (L.Z[n - k][2] + (n - k - 1 >= 0 ? L.Z[n - k - 1][2] : 0)) / 2; dctx.strokeStyle = "#c0392b"; dctx.lineWidth = 1.5; dctx.setLineDash([6, 4]); dctx.beginPath(); dctx.moveTo(0, y(hc)); dctx.lineTo(SIZE, y(hc)); dctx.stroke(); dctx.setLineDash([]); }
      dctx.fillStyle = "rgba(0,0,0,0.55)"; dctx.font = "11px sans-serif"; dctx.fillText("height 0 to " + H.toFixed(2), 6, DH - 4);
    }

    canvas.addEventListener("pointerdown", function (e) {
      e.preventDefault(); stop(); var w = toWorld(e), best = -1, bd = 0.3;
      S.X.forEach(function (p, i) { var d = Math.hypot(p[0] - w[0], p[1] - w[1]); if (d < bd) { bd = d; best = i; } });
      snapshot();
      if (best >= 0) { S.drag = best; try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* synthetic events */ } draw(); }
      else if (Math.abs(w[0]) < 4.95 && Math.abs(w[1]) < 4.95) { S.X.push([r2(w[0]), r2(w[1])]); S.k = Math.min(S.k + 1, S.X.length); recompute(); }
    });
    canvas.addEventListener("pointermove", function (e) { if (S.drag < 0) return; var w = toWorld(e); S.X[S.drag] = [r2(Math.max(-4.95, Math.min(4.95, w[0]))), r2(Math.max(-4.95, Math.min(4.95, w[1])))]; recompute(); });
    function end() { if (S.drag >= 0) { S.drag = -1; draw(); } }
    canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);
    dcan.addEventListener("pointerdown", function (e) {
      e.preventDefault(); if (!dv) return; stop();
      var r = dcan.getBoundingClientRect(), py = (e.clientY - r.top) / r.height * DH, h = (dv.bot - py) / (dv.bot - dv.top) * dv.H, n = S.X.length, c = 0;
      for (var m = 0; m < n - 1; m++) if (S.L.Z[m][2] <= h) c++;
      S.k = Math.max(1, n - c); draw();
    });

    loadPreset(sel.value);
    if (hash.k !== undefined) { S.k = Math.max(1, Math.min(+hash.k || 1, S.X.length)); draw(); }
    window.addEventListener("hashchange", function () { location.reload(); });
    window.hclustDemo = { S: S, draw: draw, API: API };
  };
})();
