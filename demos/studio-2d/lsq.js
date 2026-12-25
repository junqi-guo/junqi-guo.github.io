/* Least squares for the studio demos: minimum-norm solution of min ||A w - y|| through a one-sided Jacobi SVD,
 * with the same cut-off as NumPy's lstsq (singular values below rcond * s_max are treated as zero,
 * rcond = machine epsilon * max(rows, cols)). Small problems only (up to a few hundred columns).
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 */
(function (root) {
  "use strict";
  // SVD of an m x n matrix with m >= n (array of rows): returns U (m x n), s (n), V (n x n)
  function svdTall(A) {
    var m = A.length, n = A[0].length, U = A.map(function (r) { return r.slice(); }), V = [], i, j, k;
    for (i = 0; i < n; i++) { V.push(new Float64Array(n)); V[i][i] = 1; }
    for (var sweep = 0; sweep < 60; sweep++) {
      var off = 0;
      for (j = 0; j < n - 1; j++) for (k = j + 1; k < n; k++) {
        var a = 0, b = 0, c = 0;
        for (i = 0; i < m; i++) { var x = U[i][j], z = U[i][k]; a += x * x; b += z * z; c += x * z; }
        if (Math.abs(c) <= 1e-15 * Math.sqrt(a * b) || c === 0) continue;
        off = Math.max(off, Math.abs(c) / Math.sqrt(a * b));
        var zeta = (b - a) / (2 * c), t = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        var cs = 1 / Math.sqrt(1 + t * t), sn = cs * t;
        for (i = 0; i < m; i++) { var u1 = U[i][j], u2 = U[i][k]; U[i][j] = cs * u1 - sn * u2; U[i][k] = sn * u1 + cs * u2; }
        for (i = 0; i < n; i++) { var v1 = V[i][j], v2 = V[i][k]; V[i][j] = cs * v1 - sn * v2; V[i][k] = sn * v1 + cs * v2; }
      }
      if (off < 1e-15) break;
    }
    var s = new Float64Array(n);
    for (j = 0; j < n; j++) {
      var nrm = 0; for (i = 0; i < m; i++) nrm += U[i][j] * U[i][j]; nrm = Math.sqrt(nrm); s[j] = nrm;
      if (nrm > 0) for (i = 0; i < m; i++) U[i][j] /= nrm;
    }
    return { U: U, s: s, V: V };
  }
  function transpose(A) { var m = A.length, n = A[0].length, T = []; for (var j = 0; j < n; j++) { var r = new Float64Array(m); for (var i = 0; i < m; i++) r[i] = A[i][j]; T.push(r); } return T; }
  // minimum-norm least-squares solution and the singular values used
  function lstsq(A, y, rcond) {
    var m = A.length, n = A[0].length, tall = m >= n, d = svdTall(tall ? A : transpose(A));
    var U = tall ? d.U : d.V, V = tall ? d.V : d.U, s = d.s, r = s.length;  // A = U diag(s) V^T in both cases
    var smax = 0; for (var q = 0; q < r; q++) smax = Math.max(smax, s[q]);
    var cut = (rcond == null ? 2.220446049250313e-16 * Math.max(m, n) : rcond) * smax;
    var w = new Float64Array(n), rank = 0;
    for (var k = 0; k < r; k++) {
      if (s[k] <= cut) continue; rank++;
      var uy = 0; for (var i = 0; i < m; i++) uy += U[i][k] * y[i];
      var c = uy / s[k];
      for (var j = 0; j < n; j++) w[j] += c * V[j][k];
    }
    return { w: w, s: s, rank: rank };
  }
  function rng(seed) {  // mulberry32
    var a = seed >>> 0;
    return function () { a = (a + 0x6D2B79F5) >>> 0; var t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  var API = { lstsq: lstsq, svdTall: svdTall, rng: rng, gauss: gauss };
  if (typeof module !== "undefined" && module.exports) module.exports = API; else root.StudioLsq = API;
})(typeof window !== "undefined" ? window : this);
