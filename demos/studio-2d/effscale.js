/* EfficientNet compound-scaling calculator: parameters and multiply-adds of EfficientNet-B0 scaled by depth d, width w, resolution r.
   Written for the Hands-on AI & STEM Teaching Studio (MIT). Structure = Table 1 of Tan & Le (2019), with the rounding rules of
   torchvision's efficientnet.py (channels to multiples of 8, layers rounded up); checked against PyTorch by check_effscale.py. */
(function (root) {
  // expand ratio, kernel, stride, input channels, output channels, layers (B0)
  var STAGES = [[1, 3, 1, 32, 16, 1], [6, 3, 2, 16, 24, 2], [6, 5, 2, 24, 40, 2], [6, 3, 2, 40, 80, 3],
                [6, 5, 1, 80, 112, 3], [6, 5, 2, 112, 192, 4], [6, 3, 1, 192, 320, 1]];
  function divisible(v, d) { d = d || 8; var n = Math.max(d, Math.floor((v + d / 2) / d) * d); if (n < 0.9 * v) n += d; return n; }
  function convOut(h, k, s) { var p = (k - 1) >> 1; return Math.floor((h + 2 * p - k) / s) + 1; }
  // returns {params, macs, layers, stages:[...]} ; macs counts multiply-adds of convolutions and dense layers (batch-norm, activations and SE gating not counted)
  function count(d, w, res, classes) {
    classes = classes || 1000;
    var P = 0, M = 0, h = res, rows = [], nblocks = 0;
    function conv(cin, cout, k, s, groups, bias) { var ho = convOut(h, k, s); var wts = k * k * (cin / groups) * cout; P += wts + (bias ? cout : 0); M += wts * ho * ho; h = ho; }
    function bn(c) { P += 2 * c; }
    var stem = divisible(32 * w);
    conv(3, stem, 3, 2, 1, false); bn(stem);
    rows.push({ name: "stem", res: h, ch: stem, layers: 1 });
    STAGES.forEach(function (st, i) {
      var cin = divisible(st[3] * w), cout = divisible(st[4] * w), n = Math.ceil(st[5] * d), p0 = P, m0 = M;
      for (var j = 0; j < n; j++) {
        var bin = j === 0 ? cin : cout, s = j === 0 ? st[2] : 1, exp = divisible(bin * st[0]);
        if (exp !== bin) { conv(bin, exp, 1, 1, 1, false); bn(exp); }
        conv(exp, exp, st[1], s, exp, false); bn(exp);
        var sq = Math.max(1, Math.floor(bin / 4));            // squeeze-and-excitation: two 1x1 convolutions with bias on the pooled vector
        P += exp * sq + sq + sq * exp + exp; M += exp * sq + sq * exp;
        var hh = h; conv(exp, cout, 1, 1, 1, false); bn(cout); h = hh;
        nblocks++;
      }
      rows.push({ name: "stage " + (i + 1), res: h, ch: cout, layers: n, params: P - p0, macs: M - m0 });
    });
    var last = divisible(320 * w), head = 4 * last;
    conv(last, head, 1, 1, 1, false); bn(head);
    P += head * classes + classes; M += head * classes;
    rows.push({ name: "head", res: h, ch: head, layers: 1 });
    return { params: P, macs: M, blocks: nblocks, stages: rows };
  }
  var api = { count: count, divisible: divisible, STAGES: STAGES };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.EffScale = api;
})(this);
