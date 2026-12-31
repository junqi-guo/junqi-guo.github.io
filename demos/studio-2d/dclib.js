/* DBSCAN, hierarchical clustering and HDBSCAN: the calculations of dcstep.html (03-19), without any drawing. Also run in Node by
 * demo-builds/check_dcstep.py and make_figures_dc.py. dbscan() is taken over from the studio's older demo cluster.js; linkage(), cut(), leafOrder()
 * and the data sets three, chain, bridge and sizes from hclust.js (both written for this studio). Needs kmlib.js.
 * Written for the Hands-on AI Teaching Studio. Licence: MIT. */
(function (root) {
  "use strict";
  var K = typeof module !== "undefined" && module.exports ? require("./kmlib.js") : root.KM, range = K.range, sum = K.sum;

  /* ---------- small examples ---------- */
  // thirteen lamps on a map; with radius 1.5 and minPts 4 there are two groups, two border lamps and two lonely lamps
  var LAMPS = [[1, 6], [2, 6], [1, 5], [2, 5], [3, 5], [4, 4], [5, 3], [7, 2], [8, 2], [7, 1], [8, 1], [9, 3], [9, 6]], NAMES = "ABCDEFGHKLMNP".split("");
  var STOPS = [[0, 0], [1, 0], [7, 0], [12, 0], [16, 0]], SN = "ABCDE".split("");        // five stops along a road, in km

  function dist(a, b) { return Math.sqrt(K.d2(a, b)); }
  function matrix(X) { return X.map(function (a) { return Float64Array.from(X, function (b) { return dist(a, b); }); }); }

  /* ---------- DBSCAN ---------- */
  // labels: -1 = noise; kind: 2 core, 1 border, 0 noise; the neighbourhood contains the point itself; order = the points in the order in which they join
  function dbscan(X, eps, minPts, first, D) {
    D = D || matrix(X); var n = X.length, nb = [], core = [], labels = [], order = [], from = new Array(n).fill(-1), i, seq = range(n);
    if (first != null) { seq.splice(first, 1); seq.unshift(first); }
    for (i = 0; i < n; i++) { var l = []; for (var j = 0; j < n; j++) if (D[i][j] <= eps + 1e-12) l.push(j); nb.push(l); core.push(l.length >= minPts); labels.push(-1); }
    var cl = 0;
    seq.forEach(function (s) {
      if (labels[s] !== -1 || !core[s]) return;
      var queue = [s]; labels[s] = cl; order.push({ i: s, c: cl, from: -1 });
      while (queue.length) { var p = queue.shift(); nb[p].forEach(function (q) { if (labels[q] !== -1) return; labels[q] = cl; from[q] = p; order.push({ i: q, c: cl, from: p }); if (core[q]) queue.push(q); }); }
      cl++;
    });
    return { labels: labels, kind: core.map(function (c, t) { return c ? 2 : labels[t] >= 0 ? 1 : 0; }), clusters: cl, nb: nb, order: order, from: from, noise: labels.filter(function (v) { return v < 0; }).length };
  }
  // distance of every point to its m-th nearest point, the point itself counts as the first
  function coreDist(X, m, D) { D = D || matrix(X); return D.map(function (r) { var s = Array.from(r).sort(function (a, b) { return a - b; }); return s[Math.min(m, s.length) - 1]; }); }

  /* ---------- merging ---------- */
  var LINKS = { single: "single", complete: "complete", average: "average", ward: "Ward" };
  function update(method, sa, sb, sk, dak, dbk, dab) {   // Lance-Williams: the distance from the merged group to a third group
    if (method === "single") return Math.min(dak, dbk); if (method === "complete") return Math.max(dak, dbk); if (method === "average") return (sa * dak + sb * dbk) / (sa + sb);
    return Math.sqrt(Math.max(0, ((sa + sk) * dak * dak + (sb + sk) * dbk * dbk - sk * dab * dab) / (sa + sb + sk)));
  }
  // SciPy-style rows [a, b, height, size]; the group made in row t has the number n + t; members[t] lists the points of both sides
  function linkage(X, method, D0) {
    var n = X.length, D = (D0 || matrix(X)).map(function (r) { return Float64Array.from(r); }), act = range(n), id = range(n), size = new Array(n).fill(1), mem = range(n).map(function (i) { return [i]; }), Z = [], M = [], tabs = n <= 8 ? [snap()] : null;
    function snap() { return { ids: act.map(function (i) { return mem[i].slice(); }), D: act.map(function (i) { return act.map(function (j) { return i === j ? 0 : D[i][j]; }); }) }; }
    for (var t = 0; t < n - 1; t++) {
      var best = Infinity, bi = -1, bj = -1;
      for (var x = 0; x < act.length; x++) for (var y = x + 1; y < act.length; y++) if (D[act[x]][act[y]] < best) { best = D[act[x]][act[y]]; bi = act[x]; bj = act[y]; }
      Z.push([Math.min(id[bi], id[bj]), Math.max(id[bi], id[bj]), best, size[bi] + size[bj]]); M.push(id[bi] < id[bj] ? [mem[bi], mem[bj]] : [mem[bj], mem[bi]]);
      act.forEach(function (k) { if (k !== bi && k !== bj) D[bi][k] = D[k][bi] = update(method, size[bi], size[bj], size[k], D[bi][k], D[bj][k], best); });
      act.splice(act.indexOf(bj), 1); id[bi] = n + t; size[bi] += size[bj]; mem[bi] = mem[bi].concat(mem[bj]); if (tabs) tabs.push(snap());
    }
    return { Z: Z, M: M, n: n, tabs: tabs };
  }
  function relabel(R) { var map = {}, c = 0; return R.map(function (r) { if (!(r in map)) map[r] = c++; return map[r]; }); }
  function undo(L, m) { var p = range(2 * L.n), i; function f(x) { while (p[x] !== x) x = p[x]; return x; } for (i = 0; i < m; i++) p[L.Z[i][0]] = p[L.Z[i][1]] = L.n + i; return relabel(range(L.n).map(f)); }
  function cut(L, k) { return undo(L, Math.max(0, L.n - Math.max(1, k))); }                             // k groups
  function cutAt(L, h) { return undo(L, L.Z.filter(function (z) { return z[2] <= h + 1e-12; }).length); }  // all merges up to height h
  function leafOrder(L) { if (L.n < 2) return range(L.n); var out = []; (function w(c) { if (c < L.n) { out.push(c); return; } var z = L.Z[c - L.n]; w(z[0]); w(z[1]); })(2 * L.n - 2); return out; }
  // x position and height of every node: leaves 0, 1, 2, ... in leaf order
  function layout(L) { var n = L.n, x = [], h = new Array(n).fill(0); leafOrder(L).forEach(function (i, p) { x[i] = p; }); L.Z.forEach(function (z, t) { x[n + t] = (x[z[0]] + x[z[1]]) / 2; h[n + t] = z[2]; }); return { x: x, h: h }; }
  // the pair of points (single, complete) or the two means (average, Ward) behind a merge
  function why(X, A, B, method) {
    if (method === "single" || method === "complete") { var s = method === "single" ? 1 : -1, b = Infinity, p = null; A.forEach(function (i) { B.forEach(function (j) { var d = s * dist(X[i], X[j]); if (d < b) { b = d; p = [X[i], X[j]]; } }); }); return p; }
    return [K.centre(X, A), K.centre(X, B)];
  }
  function sse(X, I) { var m = K.centre(X, I); return sum(I.map(function (i) { return K.d2(X[i], m); })); }

  /* ---------- roads: the minimum spanning tree (Prim) ---------- */
  function mst(D) {
    var n = D.length, near = new Array(n).fill(0), w = Array.from(D[0]), inn = new Array(n).fill(false), E = []; inn[0] = true;
    for (var t = 1; t < n; t++) { var b = -1; for (var i = 0; i < n; i++) if (!inn[i] && (b < 0 || w[i] < w[b])) b = i; inn[b] = true; E.push([near[b], b, w[b]]); for (i = 0; i < n; i++) if (!inn[i] && D[b][i] < w[i]) { w[i] = D[b][i]; near[i] = b; } }
    return E.sort(function (a, b2) { return a[2] - b2[2]; });
  }
  function mutual(D, c) { return D.map(function (r, i) { return Float64Array.from(r, function (d, j) { return i === j ? 0 : Math.max(d, c[i], c[j]); }); }); }

  /* ---------- HDBSCAN: tree over all radii, small splits removed, the most stable groups kept (excess of mass, as in scikit-learn) ---------- */
  function hdbscan(X, minSize, minPts) {
    var n = X.length; minPts = minPts || minSize; if (n < 3 || n < minSize) return { labels: new Array(n).fill(-1), nodes: [], clusters: 0 };
    var D = matrix(X), c = coreDist(X, minPts, D), L = linkageFrom(mst(mutual(D, c)), n), nodes = [{ id: 0, parent: -1, birth: 0, out: [], kids: [] }], at = [];
    function leaves(v) { if (v < n) return [v]; var o = [], s = [v]; while (s.length) { var u = s.pop(); if (u < n) o.push(u); else s.push(L.Z[u - n][0], L.Z[u - n][1]); } return o; }
    function size(v) { return v < n ? 1 : L.Z[v - n][3]; }
    (function () {
      var st = [[2 * n - 2, 0]];
      while (st.length) {
        var q = st.pop(), v = q[0], g = q[1]; if (v < n) { continue; }
        var z = L.Z[v - n], lam = z[2] > 0 ? 1 / z[2] : 1e12, a = z[0], b = z[1], A = size(a) >= minSize, B = size(b) >= minSize;
        if (A && B) [a, b].forEach(function (u) { nodes.push({ id: nodes.length, parent: g, birth: lam, out: [], kids: [], n0: size(u) }); nodes[g].kids.push(nodes.length - 1); nodes[g].out.push([size(u), lam]); st.push([u, nodes.length - 1]); });
        else [[a, A], [b, B]].forEach(function (u) { if (u[1]) st.push([u[0], g]); else leaves(u[0]).forEach(function (i) { nodes[g].out.push([1, lam]); at[i] = [g, lam]; }); });
      }
    })();
    nodes[0].n0 = n; nodes.forEach(function (d) { d.stab = sum(d.out.map(function (o) { return o[0] * (o[1] - d.birth); })); d.death = Math.max.apply(null, d.out.map(function (o) { return o[1]; }).concat(d.birth)); });
    var best = nodes.map(function (d) { return d.stab; }), sel = nodes.map(function (_, i) { return i > 0; });
    for (var i = nodes.length - 1; i > 0; i--) { var s = sum(nodes[i].kids.map(function (k) { return best[k]; })); if (nodes[i].kids.length && s > nodes[i].stab) { sel[i] = false; best[i] = s; } else (function kill(k) { nodes[k].kids.forEach(function (u) { sel[u] = false; kill(u); }); })(i); }
    var lab = range(n).map(function (p) { var g = at[p][0]; while (g > 0 && !sel[g]) g = nodes[g].parent; return g > 0 ? g : -1; }), map = {}, k = 0;
    nodes.forEach(function (d, j) { d.sel = sel[j]; if (sel[j]) map[j] = k++; }); return { labels: lab.map(function (g) { return g < 0 ? -1 : map[g]; }), nodes: nodes, clusters: k, core: c, map: map };
  }
  function linkageFrom(E, n) { var p = range(2 * n), sz = new Array(2 * n).fill(1), Z = []; function f(x) { while (p[x] !== x) x = p[x] = p[p[x]]; return x; } E.forEach(function (e, t) { var a = f(e[0]), b = f(e[1]); Z.push([Math.min(a, b), Math.max(a, b), e[2], sz[a] + sz[b]]); p[a] = p[b] = n + t; sz[n + t] = sz[a] + sz[b]; }); return { Z: Z, n: n }; }

  /* ---------- data ---------- */
  function r2(v) { return Math.round(v * 100) / 100; }
  function blob(r, X, n, cx, cy, s) { for (var i = 0; i < n; i++) X.push([r2(cx + s * K.gauss(r)), r2(cy + s * K.gauss(r))]); }
  var MORE = {
    three: { label: "Three small groups", Y: function (i) { return Math.floor(i / 12); }, make: function (r, X) { blob(r, X, 12, -2.5, 2, 0.6); blob(r, X, 12, 2.4, 2.2, 0.6); blob(r, X, 12, 0, -2.4, 0.7); } },
    chain: { label: "Two curved bands", Y: function (i) { return i % 2; }, make: function (r, X) { for (var i = 0; i < 22; i++) { var t = Math.PI * i / 21; X.push([r2(-1 + 2.6 * Math.cos(t) + 0.12 * K.gauss(r)), r2(-0.4 + 2.6 * Math.sin(t) + 0.12 * K.gauss(r))]); X.push([r2(1 - 2.6 * Math.cos(t) + 0.12 * K.gauss(r)), r2(0.4 - 2.6 * Math.sin(t) + 0.12 * K.gauss(r))]); } } },
    bridge: { label: "Two groups and a thin bridge", Y: function (i) { return i < 14 ? 0 : i < 28 ? 1 : 2; }, make: function (r, X) { blob(r, X, 14, -2.8, 0, 0.7); blob(r, X, 14, 2.8, 0, 0.7); for (var i = 0; i < 6; i++) X.push([r2(-1.5 + 3 * i / 5), r2(0.15 * K.gauss(r))]); } },
    sizes: { label: "One wide group, one tight group", Y: function (i) { return i < 22 ? 0 : 1; }, make: function (r, X) { blob(r, X, 22, -1.6, 0.5, 1.3); blob(r, X, 10, 3, -2.5, 0.35); } },
    // town and country: two tight groups close together, one wide group, some lonely points
    density: { label: "Tight and wide groups", Y: function (i) { return i < 40 ? 0 : i < 80 ? 1 : i < 120 ? 2 : 3; }, make: function (r, X) { blob(r, X, 40, -3.1, 2.4, 0.22); blob(r, X, 40, -1.7, 2.4, 0.22); blob(r, X, 40, 1.6, -1.4, 0.95); for (var i = 0; i < 8; i++) X.push([r2((r() * 2 - 1) * 4.6), r2((r() * 2 - 1) * 4.6)]); } },
  };
  var DATA = {}; ["blobs3", "blobs4", "uneven", "stretched", "moons", "rings", "noisy", "uniform"].forEach(function (k) { DATA[k] = K.PRESETS[k].label; }); Object.keys(MORE).forEach(function (k) { DATA[k] = MORE[k].label; }); DATA.empty = K.PRESETS.empty.label;
  function preset(name) { if (!MORE[name]) return K.preset(name); var X = [], o = { X: [], Y: [] }; MORE[name].make(K.rng(23 + name.length * 5), X); X.forEach(function (p, i) { if (Math.abs(p[0]) < 4.95 && Math.abs(p[1]) < 4.95) { o.X.push(p); o.Y.push(MORE[name].Y(i)); } }); return o; }
  // adjusted Rand index of any two lists of labels
  function ari(L, Y) { var a = relabel(L), b = relabel(Y); return K.ari(K.table(a, b, Math.max.apply(null, a) + 1, Math.max.apply(null, b) + 1)); }

  /* ---------- distances in many dimensions: how much nearer is the nearest point than the farthest? ---------- */
  function contrast(d, n, seed) { var r = K.rng(seed || 1), P = range(n).map(function () { return Float64Array.from(range(d), function () { return r(); }); }), all = []; P.forEach(function (a, i) { for (var j = i + 1; j < n; j++) all.push(dist(a, P[j])); }); var N = P.map(function (a, i) { var lo = Infinity, hi = 0; P.forEach(function (b, j) { if (i === j) return; var q = dist(a, b); if (q < lo) lo = q; if (q > hi) hi = q; }); return [lo, hi]; }); return { all: all, ratio: K.mean(N.map(function (q) { return q[0] / q[1]; })), near: K.mean(N.map(function (q) { return q[0]; })), far: K.mean(N.map(function (q) { return q[1]; })) }; }

  /* ---------- ink: every dark pixel is a point; groups by DBSCAN on the pixel grid ---------- */
  function inkGroups(px, W, H, eps, minPts) {            // px: 0/1 per pixel; returns a label per pixel (-1 paper, -2 noise)
    var L = new Int32Array(W * H).fill(-1), O = [], e = Math.floor(eps), a, b, c = 0; for (a = -e; a <= e; a++) for (b = -e; b <= e; b++) if (a * a + b * b <= eps * eps + 1e-9) O.push([a, b]);
    function nb(p) { var x = p % W, y = (p - x) / W, o = []; O.forEach(function (q) { var u = x + q[0], v = y + q[1]; if (u >= 0 && u < W && v >= 0 && v < H && px[v * W + u]) o.push(v * W + u); }); return o; }
    for (var p = 0; p < W * H; p++) if (px[p]) L[p] = -2;
    for (p = 0; p < W * H; p++) { if (L[p] !== -2) continue; var N = nb(p); if (N.length < minPts) continue; var st = [p]; L[p] = c; while (st.length) { var q = st.pop(), M = nb(q); if (M.length < minPts) continue; M.forEach(function (z) { if (L[z] === -2) { L[z] = c; st.push(z); } }); } c++; }
    return { L: L, n: c };
  }

  var DC = { K: K, LAMPS: LAMPS, NAMES: NAMES, STOPS: STOPS, SN: SN, dist: dist, matrix: matrix, dbscan: dbscan, coreDist: coreDist, LINKS: LINKS, update: update, linkage: linkage, linkageFrom: linkageFrom, cut: cut, cutAt: cutAt, leafOrder: leafOrder, layout: layout, why: why, sse: sse, mst: mst, mutual: mutual, hdbscan: hdbscan, DATA: DATA, preset: preset, ari: ari, relabel: relabel, contrast: contrast, inkGroups: inkGroups };
  if (typeof module !== "undefined" && module.exports) module.exports = DC; else root.DC = DC;
})(this);
