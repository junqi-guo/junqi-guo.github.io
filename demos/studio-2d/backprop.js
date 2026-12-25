/* Backpropagation in a 2-2-2 sigmoid network, step by step.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Starting numbers: Matt Mazur, "A Step by Step Backpropagation Example" (2015) - numbers only, recomputed here.
 * Every value, gradient and update was checked against PyTorch (demo-builds/check_backprop.py).
 * Works with mouse and touch; presets from the URL hash, e.g. backprop.html#step=8&w=w5
 */
function BackpropDemo() {
  "use strict";
  var app = document.getElementById("app");
  var CLASSIC = { w1: 0.15, w2: 0.20, w3: 0.25, w4: 0.30, w5: 0.40, w6: 0.45, w7: 0.50, w8: 0.55, b1: 0.35, b2: 0.35, b3: 0.60, b4: 0.60 };
  var CLASSIC_X = { i1: 0.05, i2: 0.10, t1: 0.01, t2: 0.99 };
  var PNAMES = ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "b1", "b2", "b3", "b4"];
  var P = copy(CLASSIC), X = copy(CLASSIC_X), lr = 0.5;
  var step = 0, sel = "w5", vertical = false, history = [], trained = 0, timer = null, seed = 1;

  function copy(o) { var r = {}; for (var k in o) r[k] = o[k]; return r; }
  function sig(z) { return 1 / (1 + Math.exp(-z)); }

  /* ---------- the network ---------- */
  function forward(p, x) {
    var v = {};
    v.h1n = p.w1 * x.i1 + p.w2 * x.i2 + p.b1; v.h1 = sig(v.h1n);
    v.h2n = p.w3 * x.i1 + p.w4 * x.i2 + p.b2; v.h2 = sig(v.h2n);
    v.o1n = p.w5 * v.h1 + p.w6 * v.h2 + p.b3; v.o1 = sig(v.o1n);
    v.o2n = p.w7 * v.h1 + p.w8 * v.h2 + p.b4; v.o2 = sig(v.o2n);
    v.E1 = 0.5 * Math.pow(x.t1 - v.o1, 2); v.E2 = 0.5 * Math.pow(x.t2 - v.o2, 2); v.E = v.E1 + v.E2;
    return v;
  }
  function backward(p, x, v) {
    var g = {};
    g.o1d = v.o1 - x.t1; g.o1s = v.o1 * (1 - v.o1); g.o1 = g.o1d * g.o1s;
    g.o2d = v.o2 - x.t2; g.o2s = v.o2 * (1 - v.o2); g.o2 = g.o2d * g.o2s;
    g.w5 = g.o1 * v.h1; g.w6 = g.o1 * v.h2; g.b3 = g.o1;
    g.w7 = g.o2 * v.h1; g.w8 = g.o2 * v.h2; g.b4 = g.o2;
    g.h1d = g.o1 * p.w5 + g.o2 * p.w7; g.h1s = v.h1 * (1 - v.h1); g.h1 = g.h1d * g.h1s;
    g.h2d = g.o1 * p.w6 + g.o2 * p.w8; g.h2s = v.h2 * (1 - v.h2); g.h2 = g.h2d * g.h2s;
    g.w1 = g.h1 * x.i1; g.w2 = g.h1 * x.i2; g.b1 = g.h1;
    g.w3 = g.h2 * x.i1; g.w4 = g.h2 * x.i2; g.b2 = g.h2;
    return g;
  }
  function sgd(p, g, eta) { var q = {}; PNAMES.forEach(function (k) { q[k] = p[k] - eta * g[k]; }); return q; }

  /* ---------- formatting ---------- */
  function f(x) {
    var a = Math.abs(x);
    if (a === 0) return "0";
    if (a >= 0.01) return x.toFixed(4);
    return x.toPrecision(3);
  }
  function fp(x) { return x < 0 ? "(" + f(x) + ")" : f(x); }   // parenthesise negatives inside products
  function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;"); }
  var SUB = { w1: "w_1", w2: "w_2", w3: "w_3", w4: "w_4", w5: "w_5", w6: "w_6", w7: "w_7", w8: "w_8", b1: "b_1", b2: "b_2", b3: "b_3", b4: "b_4" };

  /* ---------- layout ---------- */
  var EDGES = [
    { id: "w1", a: "i1", b: "h1" }, { id: "w2", a: "i2", b: "h1" }, { id: "w3", a: "i1", b: "h2" }, { id: "w4", a: "i2", b: "h2" },
    { id: "w5", a: "h1", b: "o1" }, { id: "w6", a: "h2", b: "o1" }, { id: "w7", a: "h1", b: "o2" }, { id: "w8", a: "h2", b: "o2" },
  ];
  var BIAS = { b1: "h1", b2: "h2", b3: "o1", b4: "o2" };
  var NW = 140, NH = 50, R = 26;
  function layout() {
    var L;
    if (!vertical) {
      L = { W: 850, H: 480, i1: [62, 140], i2: [62, 335], h1: [350, 140], h2: [350, 335], o1: [640, 140], o2: [640, 335], E: [792, 238], t1: [792, 70], t2: [792, 405] };
      ["b1", "b2", "b3", "b4"].forEach(function (b) { var n = L[BIAS[b]]; L[b] = [n[0] - 70, n[1] + (n[1] < 200 ? -62 : 92)]; });
    } else {
      L = { W: 480, H: 830, i1: [128, 52], i2: [352, 52], h1: [128, 292], h2: [352, 292], o1: [128, 532], o2: [352, 532], E: [240, 760], t1: [62, 760], t2: [418, 760] };
      ["b1", "b2", "b3", "b4"].forEach(function (b) { var n = L[BIAS[b]]; L[b] = [n[0] < 240 ? 60 : 420, n[1] - 70]; });
    }
    return L;
  }
  function isNeuron(id) { return id[0] === "h" || id[0] === "o"; }
  function anchor(L, id, toward) {
    var p = L[id], q = L[toward];
    if (!isNeuron(id)) {   // circle (inputs, E)
      var dx = q[0] - p[0], dy = q[1] - p[1], d = Math.sqrt(dx * dx + dy * dy) || 1;
      return [p[0] + dx / d * R, p[1] + dy / d * R];
    }
    if (!vertical) return [p[0] + (q[0] > p[0] ? NW / 2 : -NW / 2), p[1]];
    return [p[0], p[1] + (q[1] > p[1] ? NH / 2 : -NH / 2)];
  }
  function edgeLine(L, e) { return [anchor(L, e.a, e.b), anchor(L, e.b, e.a)]; }
  function crossing(e) { return (e.a.slice(1) !== e.b.slice(1)); }

  /* ---------- the walkthrough ---------- */
  var V, G, P1, V2, STEPS;
  function prepare() {
    V = forward(P, X); G = backward(P, X, V); P1 = sgd(P, G, lr); V2 = forward(P1, X);
    STEPS = buildSteps();
    if (step >= STEPS.length) step = STEPS.length - 1;
  }

  function chips(list) {
    var h = '<div class="bp-chips">';
    list.forEach(function (c, i) {
      if (i) h += "<span>" + (c.op || "×") + "</span>";
      h += '<span class="bp-chip ' + c.cls + '"><small>' + c.name + "</small>" + c.val + "</span>";
    });
    return h + "</div>";
  }
  function table(head, rows) {
    var h = '<table class="bp-tbl"><tr>' + head.map(function (x) { return "<th>" + x + "</th>"; }).join("") + "</tr>";
    rows.forEach(function (r) { h += "<tr>" + r.map(function (x) { return "<td>" + x + "</td>"; }).join("") + "</tr>"; });
    return h + "</table>";
  }

  function buildSteps() {
    var S = [], v = V, g = G, p = P, x = X;
    function hidden(n, wa, wb, b, show) {
      return {
        ph: "f", title: "Forward: hidden neuron " + n, hl: ["i1", "i2", b, n], edges: [wa, wb, b], pulse: [[wa, 1], [wb, 1], [b, 1]], show: show,
        text: "Neuron " + n + " multiplies each input by the weight on its arrow, adds them up together with its bias — that sum is called <b>net</b> — and then squashes it with the sigmoid function to get its output <b>out</b>, a number between 0 and 1.",
        tex: ["net_{" + n.replace(/(\d)/, "_$1") + "} = " + SUB[wa] + " i_1 + " + SUB[wb] + " i_2 + " + SUB[b] + " = " + f(p[wa]) + "\\cdot" + f(x.i1) + " + " + f(p[wb]) + "\\cdot" + f(x.i2) + " + " + f(p[b]) + " = \\mathbf{" + f(v[n + "n"]) + "}",
          "out_{" + n.replace(/(\d)/, "_$1") + "} = \\sigma(net) = \\frac{1}{1+e^{-" + f(v[n + "n"]) + "}} = \\mathbf{" + f(v[n]) + "}"],
      };
    }
    function output(n, wa, wb, b, show) {
      return {
        ph: "f", title: "Forward: output neuron " + n, hl: ["h1", "h2", b, n], edges: [wa, wb, b], pulse: [[wa, 1], [wb, 1], [b, 1]], show: show,
        text: "The output neurons do exactly the same, but their inputs are the outputs of the hidden neurons.",
        tex: ["net_{" + n.replace(/(\d)/, "_$1") + "} = " + SUB[wa] + "\\, out_{h_1} + " + SUB[wb] + "\\, out_{h_2} + " + SUB[b] + " = " + f(p[wa]) + "\\cdot" + f(v.h1) + " + " + f(p[wb]) + "\\cdot" + f(v.h2) + " + " + f(p[b]) + " = \\mathbf{" + f(v[n + "n"]) + "}",
          "out_{" + n.replace(/(\d)/, "_$1") + "} = \\sigma(" + f(v[n + "n"]) + ") = \\mathbf{" + f(v[n]) + "}"],
      };
    }
    S.push({
      ph: "s", title: "The network before we start", hl: [], edges: [], pulse: [], show: [],
      text: "Two inputs <b>i₁ = " + f(x.i1) + "</b>, <b>i₂ = " + f(x.i2) + "</b> enter on the left. We want the two outputs to be <b>t₁ = " + f(x.t1) + "</b> and <b>t₂ = " + f(x.t2) + "</b> (the targets). Every arrow has a weight w, every neuron a bias b — 12 numbers the network can learn. Each neuron is drawn in two halves: <b>net</b> (the weighted sum) and <b>out</b> (after the sigmoid σ). Press <b>Next step</b>.",
      tex: ["net = \\textstyle\\sum (\\text{weight} \\times \\text{input}) + b", "out = \\sigma(net) = \\dfrac{1}{1+e^{-net}}"],
    });
    S.push(hidden("h1", "w1", "w2", "b1", ["h1n", "h1"]));
    S.push(hidden("h2", "w3", "w4", "b2", ["h2n", "h2"]));
    S.push(output("o1", "w5", "w6", "b3", ["o1n", "o1"]));
    S.push(output("o2", "w7", "w8", "b4", ["o2n", "o2"]));
    S.push({
      ph: "e", title: "How wrong is the network? The error E", hl: ["o1", "o2", "E", "t1", "t2"], edges: ["o1E", "o2E", "t1E", "t2E"], pulse: [["o1E", 1], ["o2E", 1], ["t1E", 1], ["t2E", 1]], show: ["E"],
      text: "The network outputs " + f(v.o1) + " and " + f(v.o2) + ", but should output " + f(x.t1) + " and " + f(x.t2) + ". The squared error adds up both misses. <b>Goal:</b> change the 12 weights and biases so that E gets smaller. To know in which direction to turn each one, we need its <b>gradient</b> ∂E/∂w: how much E changes when that weight grows a tiny bit. The backward pass computes all of them in one sweep.",
      tex: ["E = \\tfrac12 (t_1 - out_{o_1})^2 + \\tfrac12 (t_2 - out_{o_2})^2", "= \\tfrac12(" + f(x.t1) + " - " + f(v.o1) + ")^2 + \\tfrac12(" + f(x.t2) + " - " + f(v.o2) + ")^2 = " + f(v.E1) + " + " + f(v.E2) + " = \\mathbf{" + f(v.E) + "}"],
    });
    S.push({
      ph: "b", title: "Backward 1 · Start at the error", hl: ["E", "o1"], edges: ["o1E"], pulse: [["o1E", -1]], show: ["o1d"],
      text: "If the output o₁ grew a little, how much would the error grow? Differentiate E with respect to out<sub>o1</sub> (the ½ cancels the square's 2). The answer is positive: o₁ is already too big (" + f(v.o1) + " instead of " + f(x.t1) + "), so making it bigger would make the error worse.",
      tex: ["\\frac{\\partial E}{\\partial out_{o_1}} = -(t_1 - out_{o_1}) = out_{o_1} - t_1 = " + f(v.o1) + " - " + f(x.t1) + " = \\mathbf{" + f(g.o1d) + "}"],
    });
    S.push({
      ph: "b", title: "Backward 2 · Through the sigmoid: the error signal δ", hl: ["o1"], edges: [], pulse: [["o1in", -1]], show: ["o1s", "o1D"],
      text: "Next step back is from out to net, through the sigmoid. Its slope has a neat formula: σ′ = out·(1 − out). Multiply the gradient that arrived by this slope (chain rule). The result, ∂E/∂net, is called the neuron's <b>error signal δ</b> (delta). It is the key number: every weight entering this neuron will use it.",
      tex: ["\\frac{\\partial out_{o_1}}{\\partial net_{o_1}} = out_{o_1}(1 - out_{o_1}) = " + f(v.o1) + "\\,(1 - " + f(v.o1) + ") = " + f(g.o1s),
        "\\delta_{o_1} = \\frac{\\partial E}{\\partial net_{o_1}} = \\frac{\\partial E}{\\partial out_{o_1}} \\cdot \\frac{\\partial out_{o_1}}{\\partial net_{o_1}} = " + f(g.o1d) + " \\times " + f(g.o1s) + " = \\mathbf{" + f(g.o1) + "}"],
    });
    S.push({
      ph: "b", title: "Backward 3 · The gradient of weight w₅", hl: ["E", "o1", "h1"], edges: ["o1E", "w5"], pulse: [["o1E", -1], ["w5", -1]], show: ["gw5"], sel: "w5",
      html: chips([{ cls: "bp-c1", name: "∂E/∂out_o1", val: f(g.o1d) }, { cls: "bp-c2", name: "∂out_o1/∂net_o1", val: f(g.o1s) }, { cls: "bp-c3", name: "∂net_o1/∂w5 = out_h1", val: f(v.h1) }, { cls: "bp-cr", name: "∂E/∂w5", val: f(g.w5), op: "=" }]),
      text: "w₅ changes the error along a chain: w₅ → net<sub>o1</sub> → out<sub>o1</sub> → E. The <b>chain rule</b> multiplies the three rates of change. The last factor is simple: net<sub>o1</sub> = w₅·out<sub>h1</sub> + …, so increasing w₅ by 1 increases net<sub>o1</sub> by out<sub>h1</sub>. In short: <b>gradient of a weight = δ of the neuron it feeds × the value that travels along it.</b>",
      tex: ["\\frac{\\partial E}{\\partial w_5} = \\frac{\\partial E}{\\partial out_{o_1}} \\cdot \\frac{\\partial out_{o_1}}{\\partial net_{o_1}} \\cdot \\frac{\\partial net_{o_1}}{\\partial w_5} = \\delta_{o_1} \\cdot out_{h_1}",
        "= " + f(g.o1) + " \\times " + f(v.h1) + " = \\mathbf{" + f(g.w5) + "}"],
    });
    S.push({
      ph: "b", title: "Backward 4 · The error signal of o₂", hl: ["E", "o2"], edges: ["o2E"], pulse: [["o2E", -1], ["o2in", -1]], show: ["o2d", "o2s", "o2D"],
      text: "Same two steps for the second output. This time the gradient is <b>negative</b>: o₂ is too small (" + f(v.o2) + " instead of " + f(x.t2) + "), so making it bigger would <i>reduce</i> the error.",
      tex: ["\\delta_{o_2} = (out_{o_2} - t_2)\\cdot out_{o_2}(1 - out_{o_2}) = " + fp(g.o2d) + " \\times " + f(g.o2s) + " = \\mathbf{" + f(g.o2) + "}"],
    });
    S.push({
      ph: "b", title: "Backward 5 · All weights and biases of the output layer", hl: ["o1", "o2", "h1", "h2", "b3", "b4"], edges: ["w6", "w7", "w8", "b3", "b4"], pulse: [["w6", -1], ["w7", -1], ["w8", -1], ["b3", -1], ["b4", -1]], show: ["gw6", "gw7", "gw8", "gb3", "gb4"],
      text: "Every other output-layer parameter follows the same rule: δ of the neuron it feeds × the value on its arrow. A bias behaves like a weight whose input is always 1, so its gradient is just δ.",
      tex: ["\\frac{\\partial E}{\\partial w_{j\\to k}} = \\delta_k \\cdot out_j, \\qquad \\frac{\\partial E}{\\partial b_k} = \\delta_k"],
      html: table(["parameter", "δ × input", "gradient"], [
        ["w₆ (h₂→o₁)", f(g.o1) + " × " + f(v.h2), "<b>" + f(g.w6) + "</b>"], ["w₇ (h₁→o₂)", fp(g.o2) + " × " + f(v.h1), "<b>" + f(g.w7) + "</b>"],
        ["w₈ (h₂→o₂)", fp(g.o2) + " × " + f(v.h2), "<b>" + f(g.w8) + "</b>"], ["b₃", f(g.o1) + " × 1", "<b>" + f(g.b3) + "</b>"], ["b₄", fp(g.o2) + " × 1", "<b>" + f(g.b4) + "</b>"]]),
    });
    S.push({
      ph: "b2", title: "Backward 6 · Into the hidden layer: two paths add up", hl: ["o1", "o2", "h1"], edges: ["w5", "w7"], pulse: [["w5", -1], ["w7", -1]], show: ["h1d"],
      text: "Hidden neuron h₁ has no target of its own — it affects the error <b>through both outputs</b>. So the error signals δ<sub>o1</sub> and δ<sub>o2</sub> travel back along the same arrows, each multiplied by the weight on its arrow, and the two contributions are <b>added</b>. (We use the old weights w₅ and w₇ — no weight changes until every gradient is known.)",
      tex: ["\\frac{\\partial E}{\\partial out_{h_1}} = \\delta_{o_1} w_5 + \\delta_{o_2} w_7 = " + f(g.o1) + "\\times" + f(p.w5) + " + " + fp(g.o2) + "\\times" + f(p.w7) + " = " + f(g.o1 * p.w5) + " + " + fp(g.o2 * p.w7) + " = \\mathbf{" + f(g.h1d) + "}"],
    });
    S.push({
      ph: "b2", title: "Backward 7 · Through h₁'s sigmoid", hl: ["h1"], edges: [], pulse: [["h1in", -1]], show: ["h1s", "h1D"],
      text: "Exactly as for the outputs: multiply by the sigmoid's slope to get h₁'s error signal δ<sub>h1</sub>. Notice how small it has become — each sigmoid multiplies by at most 0.25. In deep sigmoid networks this is why the first layers learn slowly (vanishing gradients, E4.3).",
      tex: ["\\delta_{h_1} = \\frac{\\partial E}{\\partial out_{h_1}} \\cdot out_{h_1}(1 - out_{h_1}) = " + f(g.h1d) + " \\times " + f(g.h1s) + " = \\mathbf{" + f(g.h1) + "}"],
    });
    S.push({
      ph: "b2", title: "Backward 8 · The gradients of w₁, w₂ and b₁", hl: ["h1", "i1", "i2", "b1"], edges: ["w1", "w2", "b1"], pulse: [["w1", -1], ["w2", -1], ["b1", -1]], show: ["gw1", "gw2", "gb1"], sel: "w1",
      html: chips([{ cls: "bp-c1", name: "∂E/∂out_h1 (2 paths)", val: f(g.h1d) }, { cls: "bp-c2", name: "∂out_h1/∂net_h1", val: f(g.h1s) }, { cls: "bp-c3", name: "∂net_h1/∂w1 = i1", val: f(x.i1) }, { cls: "bp-cr", name: "∂E/∂w1", val: f(g.w1), op: "=" }]) +
        table(["parameter", "δ<sub>h1</sub> × input", "gradient"], [["w₁ (i₁→h₁)", f(g.h1) + " × " + f(x.i1), "<b>" + f(g.w1) + "</b>"], ["w₂ (i₂→h₁)", f(g.h1) + " × " + f(x.i2), "<b>" + f(g.w2) + "</b>"], ["b₁", f(g.h1) + " × 1", "<b>" + f(g.b1) + "</b>"]]),
      text: "Same rule as before: δ of the neuron × the value on the arrow. Written out in full, the chain for w₁ is longer, because it reaches the error through h₁ and then through <i>both</i> outputs.",
      tex: ["\\frac{\\partial E}{\\partial w_1} = \\Big(\\delta_{o_1} w_5 + \\delta_{o_2} w_7\\Big)\\cdot out_{h_1}(1-out_{h_1}) \\cdot i_1 = \\delta_{h_1}\\, i_1 = \\mathbf{" + f(g.w1) + "}"],
    });
    S.push({
      ph: "b2", title: "Backward 9 · Hidden neuron h₂, all at once", hl: ["o1", "o2", "h2", "i1", "i2", "b2"], edges: ["w6", "w8", "w3", "w4", "b2"], pulse: [["w6", -1], ["w8", -1], ["h2in", -1], ["w3", -1], ["w4", -1], ["b2", -1]], show: ["h2d", "h2s", "h2D", "gw3", "gw4", "gb2"],
      text: "The same three moves for h₂: collect the signals from both outputs, pass through the sigmoid, multiply by each input. <b>The backward pass is complete</b>: one sweep from right to left produced all 12 gradients, with about the same amount of arithmetic as the forward pass.",
      tex: ["\\frac{\\partial E}{\\partial out_{h_2}} = \\delta_{o_1} w_6 + \\delta_{o_2} w_8 = " + f(g.h2d) + ", \\quad \\delta_{h_2} = " + f(g.h2d) + "\\times" + f(g.h2s) + " = \\mathbf{" + f(g.h2) + "}",
        "\\frac{\\partial E}{\\partial w_3} = \\delta_{h_2} i_1 = " + f(g.w3) + ", \\quad \\frac{\\partial E}{\\partial w_4} = \\delta_{h_2} i_2 = " + f(g.w4) + ", \\quad \\frac{\\partial E}{\\partial b_2} = " + f(g.b2)],
    });
    var rows = PNAMES.map(function (k) { return [k.replace(/(\d)/, "<sub>$1</sub>"), f(p[k]), f(g[k]), "<b>" + f(P1[k]) + "</b>"]; });
    S.push({
      ph: "u", title: "Update · Every weight takes a small step downhill", hl: ["h1", "h2", "o1", "o2", "b1", "b2", "b3", "b4"], edges: ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "b1", "b2", "b3", "b4"], pulse: [], show: ["upd"],
      text: "Gradient descent: move each parameter a little <b>against</b> its gradient. A positive gradient means “growing makes the error worse”, so the weight shrinks; a negative gradient makes it grow. The learning rate η = " + lr + " sets the step size.",
      tex: ["w \\leftarrow w - \\eta \\, \\frac{\\partial E}{\\partial w}, \\qquad w_5 \\leftarrow " + f(p.w5) + " - " + lr + "\\times" + f(g.w5) + " = \\mathbf{" + f(P1.w5) + "}"],
      html: table(["", "old", "gradient", "new"], rows),
    });
    var drop = (V.E - V2.E) / V.E * 100;
    S.push({
      ph: "u", title: "Forward again with the new weights", hl: ["o1", "o2", "E"], edges: ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "b1", "b2", "b3", "b4", "o1E", "o2E"],
      pulse: [["w1", 1], ["w2", 1], ["w3", 1], ["w4", 1], ["w5", 1], ["w6", 1], ["w7", 1], ["w8", 1], ["o1E", 1], ["o2E", 1]], show: ["after"],
      text: "Same input, new weights: o₁ moved towards " + f(x.t1) + ", o₂ towards " + f(x.t2) + ", and the error fell from " + f(V.E) + " to <b>" + f(V2.E) + "</b> (" + (drop >= 0 ? "−" : "+") + Math.abs(drop).toFixed(1) + "%). One step is small; training simply repeats forward → backward → update many times. Try it in <b>Train the network</b> below.",
      tex: ["out_{o_1}: " + f(V.o1) + " \\to " + f(V2.o1) + ", \\quad out_{o_2}: " + f(V.o2) + " \\to " + f(V2.o2) + ", \\quad E: " + f(V.E) + " \\to \\mathbf{" + f(V2.E) + "}"],
    });
    return S;
  }
  var PHASES = [["s", "Start"], ["f", "Forward pass"], ["e", "Error"], ["b", "Backward: output layer"], ["b2", "Backward: hidden layer"], ["u", "Update"]];

  /* ---------- drawing ---------- */
  var COL = { f: "#1d4ed8", e: "#d97706", b: "#c0392b", b2: "#c0392b", u: "#16a34a", s: "#52606d" };
  function known() {
    var k = {};
    for (var i = 0; i <= step; i++) STEPS[i].show.forEach(function (s) { k[s] = true; });
    if (k.after) { k = { after: true, upd: true }; ["h1n", "h1", "h2n", "h2", "o1n", "o1", "o2n", "o2", "E"].forEach(function (s) { k[s] = true; }); }
    return k;
  }
  function svgText(x, y, s, cls, anchorPos) { return '<text x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" class="' + (cls || "") + '" text-anchor="' + (anchorPos || "middle") + '">' + s + "</text>"; }

  function drawNet() {
    var L = layout(), K = known(), S = STEPS[step], col = COL[S.ph], hl = {}, he = {};
    S.hl.forEach(function (n) { hl[n] = true; }); S.edges.forEach(function (e) { he[e] = true; });
    var after = !!K.after, upd = !!K.upd, vv = after ? V2 : V, pw = upd ? P1 : P;
    var s = '<svg viewBox="0 0 ' + L.W + " " + L.H + '" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,Segoe UI,Arial,sans-serif">';
    s += "<style>text{paint-order:stroke;stroke:#fcfcfd;stroke-width:3px;stroke-linejoin:round;font-size:14px;fill:#1f2933}.sm{font-size:11.5px;fill:#616e7c}.v{font-size:15px;font-weight:700}.g{fill:#b42318;font-size:13px;font-weight:700}.nm{font-size:13px;font-weight:700}.up{fill:#16723a;font-weight:700}.wl{font-size:12.5px}.big{font-size:16px;font-weight:700}</style>";
    s += '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#9aa5b1"/></marker>' +
      '<marker id="ahc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="' + col + '"/></marker></defs>';
    // edges
    var labels = "";
    EDGES.forEach(function (e) {
      var ln = edgeLine(L, e), on = he[e.id], c = on ? col : "#b8c2cc", wdt = on ? 3 : 1.6 + Math.min(2.5, Math.abs(pw[e.id]) * 1.5);
      s += '<line id="e-' + e.id + '" x1="' + ln[0][0] + '" y1="' + ln[0][1] + '" x2="' + ln[1][0] + '" y2="' + ln[1][1] + '" stroke="' + c + '" stroke-width="' + wdt.toFixed(1) + '" marker-end="url(#' + (on ? "ahc" : "ah") + ')"/>';
      var t = crossing(e) ? (vertical ? (e.a[0] === "h" ? 0.28 : 0.2) : 0.27) : 0.5, lx = ln[0][0] + (ln[1][0] - ln[0][0]) * t, ly = ln[0][1] + (ln[1][1] - ln[0][1]) * t;
      var gk = K["g" + e.id] && !after, isSel = sel === e.id, h = gk ? 34 : 19, wdtB = 86;
      labels += '<g class="bp-wl" data-w="' + e.id + '"><rect x="' + (lx - wdtB / 2) + '" y="' + (ly - 11) + '" width="' + wdtB + '" height="' + h + '" rx="4" fill="#fff" stroke="' + (isSel ? "#b42318" : on ? col : "#cbd2d9") + '" stroke-width="' + (isSel ? 2 : 1) + '"/>' +
        svgText(lx, ly + 3, e.id.replace(/(\d)/, "<tspan baseline-shift='sub' font-size='9'>$1</tspan>") + " = " + (upd ? '<tspan class="up">' + f(pw[e.id]) + "</tspan>" : f(pw[e.id])), "wl") +
        (gk ? svgText(lx, ly + 18, (vertical ? "g = " : "∂E/∂" + e.id + " = ") + f(G[e.id]), "g") : "") + "</g>";
    });
    // bias boxes
    ["b1", "b2", "b3", "b4"].forEach(function (b) {
      var n = BIAS[b], bp = L[b], np = L[n], on = he[b], c = on ? col : "#b8c2cc";
      var ex = vertical ? np[0] + (bp[0] < np[0] ? -NW / 2 : NW / 2) : np[0] - 30, ey = vertical ? np[1] - 10 : np[1] + (bp[1] < np[1] ? -NH / 2 : NH / 2);
      s += '<line id="e-' + b + '" x1="' + bp[0] + '" y1="' + (bp[1] + (vertical ? 13 : bp[1] < np[1] ? 13 : -13)) + '" x2="' + ex + '" y2="' + ey + '" stroke="' + c + '" stroke-width="' + (on ? 2.5 : 1.3) + '" stroke-dasharray="4 3"/>';
      var gk = K["g" + b] && !after, h = gk ? 38 : 24, isSel = sel === b;
      labels += '<g class="bp-wl" data-w="' + b + '"><rect x="' + (bp[0] - 38) + '" y="' + (bp[1] - 12) + '" width="76" height="' + h + '" rx="4" fill="#f7f7fb" stroke="' + (isSel ? "#b42318" : on ? col : "#cbd2d9") + '" stroke-width="' + (isSel ? 2 : 1) + '"/>' +
        svgText(bp[0], bp[1] + 5, b.replace(/(\d)/, "<tspan baseline-shift='sub' font-size='9'>$1</tspan>") + " = " + (upd ? '<tspan class="up">' + f(pw[b]) + "</tspan>" : f(pw[b])), "wl") +
        (gk ? svgText(bp[0], bp[1] + 21, (vertical ? "g = " : "∂E/∂" + b + " = ") + f(G[b]), "g") : "") + "</g>";
    });
    // output -> E and targets -> E
    [["o1", "E", "o1E"], ["o2", "E", "o2E"], ["t1", "E", "t1E"], ["t2", "E", "t2E"]].forEach(function (q) {
      var a = q[0][0] === "o" ? anchor(L, q[0], "E") : L[q[0]], bb = anchor(L, "E", q[0]), on = he[q[2]], c = on ? col : "#b8c2cc";
      if (q[0][0] === "t") { var dx = bb[0] - a[0], dy = bb[1] - a[1], d = Math.sqrt(dx * dx + dy * dy); a = [a[0] + dx / d * 22, a[1] + dy / d * 22]; }
      s += '<line id="e-' + q[2] + '" x1="' + a[0] + '" y1="' + a[1] + '" x2="' + bb[0] + '" y2="' + bb[1] + '" stroke="' + c + '" stroke-width="' + (on ? 3 : 1.6) + '" marker-end="url(#' + (on ? "ahc" : "ah") + ')"/>';
    });
    s += labels;
    // inputs
    ["i1", "i2"].forEach(function (n) {
      var p = L[n], on = hl[n];
      s += '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="' + R + '" fill="#eef2f7" stroke="' + (on ? col : "#7b8794") + '" stroke-width="' + (on ? 3 : 1.5) + '"/>' +
        svgText(p[0], p[1] + 5, f(X[n]), "v") + svgText(p[0], p[1] - R - 6, n.replace(/(\d)/, "<tspan baseline-shift='sub' font-size='10'>$1</tspan>"), "nm");
    });
    // neurons
    ["h1", "h2", "o1", "o2"].forEach(function (n) {
      var p = L[n], on = hl[n], x0 = p[0] - NW / 2, y0 = p[1] - NH / 2, nk = K[n + "n"], ok = K[n];
      s += '<rect x="' + x0 + '" y="' + y0 + '" width="' + NW / 2 + '" height="' + NH + '" rx="6" fill="' + (nk ? "#dbe7ff" : "#fff") + '" stroke="none"/>' +
        '<rect x="' + p[0] + '" y="' + y0 + '" width="' + NW / 2 + '" height="' + NH + '" rx="6" fill="' + (ok ? "#c7dafc" : "#fff") + '" stroke="none"/>' +
        '<rect id="n-' + n + '" x="' + x0 + '" y="' + y0 + '" width="' + NW + '" height="' + NH + '" rx="7" fill="none" stroke="' + (on ? col : "#52606d") + '" stroke-width="' + (on ? 3.2 : 1.5) + '"/>' +
        '<line x1="' + p[0] + '" y1="' + y0 + '" x2="' + p[0] + '" y2="' + (y0 + NH) + '" stroke="#9aa5b1"/>' +
        '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="9" fill="#fff" stroke="#9aa5b1"/>' + svgText(p[0], p[1] + 4, "σ", "sm") +
        svgText(x0 + NW / 4 - 4, y0 + 15, "net", "sm") + svgText(p[0] + NW / 4 + 4, y0 + 15, "out", "sm") +
        (nk ? svgText(x0 + NW / 4 - 4, y0 + 35, f(vv[n + "n"]), "v") : svgText(x0 + NW / 4 - 4, y0 + 35, "?", "sm")) +
        (ok ? svgText(p[0] + NW / 4 + 4, y0 + 35, f(vv[n]), "v") : svgText(p[0] + NW / 4 + 4, y0 + 35, "?", "sm"));
      s += vertical ? svgText(x0 + 4, y0 - 7, n.replace(/(\d)/, "<tspan baseline-shift='sub' font-size='10'>$1</tspan>"), "nm", "start")
        : svgText(p[0], y0 - 8, n.replace(/(\d)/, "<tspan baseline-shift='sub' font-size='10'>$1</tspan>"), "nm");
      var gl = [];
      if (!after) {
        if (K[n + "d"]) gl.push("∂E/∂out = " + f(G[n + "d"]));
        if (K[n + "D"]) gl.push("δ = " + f(G[n]));
      }
      gl.forEach(function (t, i) { s += svgText(p[0], y0 + NH + 15 + i * 15, t, "g"); });
    });
    // targets and error
    ["t1", "t2"].forEach(function (n) {
      var p = L[n];
      s += '<rect x="' + (p[0] - 34) + '" y="' + (p[1] - 18) + '" width="68" height="36" rx="5" fill="#fff8eb" stroke="' + (hl[n] ? COL.e : "#d9a441") + '" stroke-width="' + (hl[n] ? 2.5 : 1.2) + '"/>' +
        svgText(p[0], p[1] - 3, "target " + n.replace(/(\d)/, "<tspan baseline-shift='sub' font-size='9'>$1</tspan>"), "sm") + svgText(p[0], p[1] + 13, f(X[n]), "v");
    });
    var ep = L.E;
    s += '<circle cx="' + ep[0] + '" cy="' + ep[1] + '" r="' + R + '" fill="' + (K.E ? "#fff1d6" : "#fff") + '" stroke="' + (hl.E ? col : "#d97706") + '" stroke-width="' + (hl.E ? 3 : 1.5) + '"/>' +
      svgText(ep[0], ep[1] + 5, "E", "big") + (K.E ? (vertical ? svgText(ep[0], ep[1] + R + 18, "E = " + f(vv.E), "v") : svgText(ep[0] - R - 8, ep[1] + 5, "E = " + f(vv.E), "v", "end")) : "");
    s += '<g id="pulses"></g></svg>';
    return s;
  }

  /* ---------- pulses ---------- */
  var anims = [];
  function pulse(svg, id, dir) {
    var ln = svg.querySelector("#e-" + id), a, b;
    if (/in$/.test(id)) {      // inside a neuron: from net (left) to out (right) or back
      var r = svg.querySelector("#n-" + id.slice(0, 2));
      if (!r) return;
      var x = +r.getAttribute("x"), y = +r.getAttribute("y"), w = +r.getAttribute("width"), h = +r.getAttribute("height");
      a = [x + w * 0.25, y + h / 2]; b = [x + w * 0.75, y + h / 2];
    } else {
      if (!ln) return;
      a = [+ln.getAttribute("x1"), +ln.getAttribute("y1")]; b = [+ln.getAttribute("x2"), +ln.getAttribute("y2")];
    }
    if (dir < 0) { var t = a; a = b; b = t; }
    var c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("r", "7"); c.setAttribute("fill", dir > 0 ? "#2563eb" : "#e5484d"); c.setAttribute("stroke", "#fff"); c.setAttribute("stroke-width", "2");
    svg.querySelector("#pulses").appendChild(c);
    anims.push({ c: c, a: a, b: b });
  }
  function runPulses(list) {
    var svg = app.querySelector(".bp-net svg");
    anims = [];
    list.forEach(function (q) { pulse(svg, q[0], q[1]); });
    if (!anims.length) return;
    var t0 = null, dur = 900, mine = anims;
    function frame(ts) {
      if (mine !== anims) return;
      if (t0 === null) t0 = ts;
      var u = Math.min(1, (ts - t0) / dur), e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      mine.forEach(function (m) { m.c.setAttribute("cx", m.a[0] + (m.b[0] - m.a[0]) * e); m.c.setAttribute("cy", m.a[1] + (m.b[1] - m.a[1]) * e); m.c.setAttribute("opacity", u < 0.85 ? 1 : (1 - u) / 0.15); });
      if (u < 1) requestAnimationFrame(frame); else mine.forEach(function (m) { m.c.remove(); });
    }
    requestAnimationFrame(frame);
  }

  /* ---------- explanation panel ---------- */
  function tex(t) {
    var d = document.createElement("div"); d.className = "bp-tex"; d.setAttribute("data-tex", t);
    try { katex.render(t, d, { displayMode: true, throwOnError: false }); } catch (err) { d.textContent = t; }
    return d;
  }
  // split a formula at its top-level "=" signs (outside braces) into aligned lines
  function splitEq(t) {
    var parts = [], depth = 0, last = 0;
    for (var i = 0; i < t.length; i++) {
      var ch = t[i];
      if (ch === "{") depth++; else if (ch === "}") depth--;
      else if (ch === "=" && depth === 0) { parts.push(t.slice(last, i)); last = i + 1; }
    }
    parts.push(t.slice(last));
    if (parts.length < 3 && !(parts.length === 2 && parts[0].trim() === "")) return null;
    var lines = [];
    if (parts[0].trim() === "") { parts.shift(); lines.push("&= " + parts.shift()); }
    else { lines.push(parts.shift() + " &= " + parts.shift()); }
    parts.forEach(function (q) { lines.push("&= " + q); });
    return "\\begin{aligned}" + lines.join(" \\\\ ") + "\\end{aligned}";
  }
  function fitTex(box) {
    Array.prototype.forEach.call(box.querySelectorAll(".bp-tex"), function (d) {
      if (d.scrollWidth <= d.clientWidth + 1) return;
      var t2 = splitEq(d.getAttribute("data-tex"));
      if (t2) { try { katex.render(t2, d, { displayMode: true, throwOnError: false }); } catch (err) { /* keep */ } }
    });
  }
  function drawExp() {
    var S = STEPS[step], box = app.querySelector(".bp-card");
    box.innerHTML = '<div class="bp-step">Step ' + step + " of " + (STEPS.length - 1) + "</div><div class=\"bp-title\">" + S.title + '</div><p class="bp-text">' + S.text + "</p>";
    if (S.tex && S.tex.length) { var lb = document.createElement("div"); lb.className = "bp-lbl"; lb.textContent = "Formula, with the numbers filled in"; box.appendChild(lb); S.tex.forEach(function (t) { box.appendChild(tex(t)); }); }
    if (S.html) { var hd = document.createElement("div"); hd.innerHTML = S.html; box.appendChild(hd); }
    fitTex(box);
  }

  /* ---------- nudge test ---------- */
  function drawNudge() {
    var d = app.querySelector("#bp-nudge"), base = forward(P, X).E, g = G[sel];
    var rows = [0.1, 0.01, 0.001].map(function (h) {
      var q = copy(P); q[sel] += h; var dE = forward(q, X).E - base;
      return ["+" + h, dE.toExponential(4), (g * h).toExponential(4), (Math.abs(dE - g * h) / Math.max(1e-300, Math.abs(dE)) * 100).toFixed(2) + "%"];
    });
    d.innerHTML = "<p>Selected: <span class=\"bp-sel\">" + sel + " = " + f(P[sel]) + "</span>. Backpropagation says ∂E/∂" + sel + " = <b>" + f(g) + "</b>. So nudging " + sel + " up by a small h should change the error by about " + f(g) + " × h. Let's test it by actually changing " + sel + " and running the forward pass again:</p>" +
      table(["nudge h", "real change of E", "gradient × h", "difference"], rows) +
      '<p class="bp-hint">The smaller the nudge, the better the prediction — that is what a derivative means. Checking every weight this way would need one extra forward pass per weight (12 here, billions in a large model); backpropagation gets all gradients in one backward pass. Click any weight or bias in the network to select it.</p>';
  }

  /* ---------- training ---------- */
  function drawCurve() {
    var cv = app.querySelector(".bp-curve"), dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    cv.width = w * dpr; cv.height = h * dpr;
    var c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
    c.font = "11px system-ui,sans-serif"; c.fillStyle = "#616e7c";
    if (history.length < 2) { c.fillText("Press a Train button to start.", 12, h / 2); return; }
    var lo = Math.log10(Math.min.apply(null, history)), hi = Math.log10(Math.max.apply(null, history));
    lo = Math.floor(lo); hi = Math.ceil(hi); if (hi === lo) hi = lo + 1;
    var ml = 42, mb = 22, pw = w - ml - 10, ph = h - mb - 10;
    c.strokeStyle = "#e4e7eb"; c.lineWidth = 1;
    for (var k = lo; k <= hi; k++) { var y = 10 + ph * (1 - (k - lo) / (hi - lo)); c.beginPath(); c.moveTo(ml, y); c.lineTo(ml + pw, y); c.stroke(); c.fillText("1e" + k, 4, y + 4); }
    c.fillText("training steps (0 – " + (history.length - 1) + ")", ml + pw / 2 - 60, h - 5);
    c.strokeStyle = "#c0392b"; c.lineWidth = 2; c.beginPath();
    history.forEach(function (e, i) { var x = ml + pw * i / (history.length - 1), y = 10 + ph * (1 - (Math.log10(e) - lo) / (hi - lo)); if (i) c.lineTo(x, y); else c.moveTo(x, y); });
    c.stroke();
  }
  function drawTrainInfo() {
    var v = forward(P, X);
    app.querySelector("#bp-tinfo").innerHTML = table(["after " + trained + " steps", "value", "target"], [["out o₁", f(v.o1), f(X.t1)], ["out o₂", f(v.o2), f(X.t2)], ["error E", v.E.toExponential(3), "0"]]);
  }
  function train(n) {
    if (!history.length) history.push(forward(P, X).E);
    for (var i = 0; i < n; i++) { var v = forward(P, X); P = sgd(P, backward(P, X, v), lr); history.push(forward(P, X).E); trained++; }
    if (history.length > 4000) { var th = []; for (var j = 0; j < history.length; j += 2) th.push(history[j]); if (th[th.length - 1] !== history[history.length - 1]) th.push(history[history.length - 1]); history = th; }
    step = 0; prepare(); render(false); drawCurve(); drawTrainInfo();
  }

  /* ---------- UI ---------- */
  function build() {
    app.innerHTML =
      '<div class="bp-bar"><button id="bp-prev">◀ Back</button><button id="bp-next" class="bp-next">Next step ▶</button><button id="bp-play">▶▶ Play all</button><button id="bp-reset">Restart</button>' +
      '<span class="grow"></span><button id="bp-replay" title="Show the moving signals of this step again">Replay animation</button></div>' +
      '<div class="bp-phases"></div>' +
      '<div class="bp-main"><div class="bp-net"></div><div class="bp-exp"><div class="bp-card"></div></div></div>' +
      '<div class="bp-legend"><span><i style="background:#2563eb"></i>forward signal</span><span><i style="background:#e5484d"></i>error signal (gradient) going back</span><span><b style="color:#b42318">red numbers</b> = gradients ∂E/∂… (on small screens “g”)</span><span><b style="color:#16723a">green</b> = updated weight</span><span>thicker arrow = larger |weight|</span></div>' +
      '<div class="bp-sec"><h2>Nudge a weight: what does a gradient mean?</h2><div id="bp-nudge"></div></div>' +
      '<div class="bp-sec"><h2>Train the network</h2><p>Each training step is one forward pass, one backward pass and one update — exactly the walkthrough above. After training, the walkthrough restarts with the trained weights: the gradients have become tiny.</p>' +
      '<div class="bp-cols"><div><div class="s2d-row"><button data-n="1">1 step</button><button data-n="100">100 steps</button><button data-n="1000">1,000 steps</button><button data-n="10000">10,000 steps</button></div>' +
      '<div class="s2d-row"><span class="s2d-label">learning rate η</span><select id="bp-lr"><option>0.1</option><option selected>0.5</option><option>1</option><option>2</option><option>5</option><option>20</option></select></div>' +
      '<div id="bp-tinfo"></div></div><div><canvas class="bp-curve"></canvas><div class="bp-hint">Error E on a log scale.</div></div></div></div>' +
      '<div class="bp-sec"><h2>Change the example</h2><p>Set your own inputs and targets, or start from random weights. The walkthrough is recomputed with every number filled in.</p>' +
      '<div class="s2d-row"><span>i₁</span><input class="bp-num" id="bp-i1" type="number" step="0.05"><span>i₂</span><input class="bp-num" id="bp-i2" type="number" step="0.05"><span>t₁</span><input class="bp-num" id="bp-t1" type="number" step="0.05" min="0" max="1"><span>t₂</span><input class="bp-num" id="bp-t2" type="number" step="0.05" min="0" max="1"></div>' +
      '<div class="s2d-row"><button id="bp-classic">Classic example</button><button id="bp-random">Random weights</button><span class="bp-hint">Targets must lie between 0 and 1 (a sigmoid cannot output more).</span></div></div>' +
      '<div class="bp-sec"><h2>Backpropagation through any formula</h2><p>The same rules work for any formula, not only for layers of neurons: split it into simple operations (a computational graph), go forwards, then send the gradient back node by node. <a href="autodiff.html" target="_blank" rel="noopener">Open the formula-graph tool</a> and type your own formula.</p></div>';
    app.querySelector(".bp-phases").innerHTML = PHASES.map(function (q) { return '<button class="bp-ph ' + q[0][0] + '" data-ph="' + q[0] + '">' + q[1] + "</button>"; }).join("");
    app.querySelector("#bp-next").onclick = function () { stopPlay(); if (step < STEPS.length - 1) { step++; render(true); } };
    app.querySelector("#bp-prev").onclick = function () { stopPlay(); if (step > 0) { step--; render(true); } };
    app.querySelector("#bp-reset").onclick = function () { stopPlay(); step = 0; render(false); };
    app.querySelector("#bp-replay").onclick = function () { runPulses(STEPS[step].pulse); };
    app.querySelector("#bp-play").onclick = function () {
      if (timer) { stopPlay(); return; }
      if (step >= STEPS.length - 1) step = 0;
      this.textContent = "❚❚ Pause"; render(true);
      timer = setInterval(function () { if (step >= STEPS.length - 1) { stopPlay(); return; } step++; render(true); }, 2600);
    };
    app.querySelector(".bp-phases").onclick = function (ev) {
      var b = ev.target.closest("[data-ph]"); if (!b) return; stopPlay();
      for (var i = 0; i < STEPS.length; i++) if (STEPS[i].ph === b.getAttribute("data-ph")) { step = i; break; }
      render(true);
    };
    app.querySelector(".bp-net").onclick = function (ev) {
      var g = ev.target.closest("[data-w]"); if (!g) return;
      sel = g.getAttribute("data-w"); render(false);
      app.querySelector("#bp-nudge").scrollIntoView({ behavior: "smooth", block: "nearest" });
    };
    Array.prototype.forEach.call(app.querySelectorAll("[data-n]"), function (b) { b.onclick = function () { stopPlay(); train(+b.getAttribute("data-n")); }; });
    app.querySelector("#bp-lr").onchange = function () { lr = +this.value; prepare(); render(false); };
    ["i1", "i2", "t1", "t2"].forEach(function (k) {
      var inp = app.querySelector("#bp-" + k); inp.value = X[k];
      inp.onchange = function () { var v = parseFloat(inp.value); if (isNaN(v)) { inp.value = X[k]; return; } if (k[0] === "t") v = Math.min(0.999, Math.max(0.001, v)); X[k] = v; inp.value = v; resetTraining(); };
    });
    app.querySelector("#bp-classic").onclick = function () { P = copy(CLASSIC); X = copy(CLASSIC_X); ["i1", "i2", "t1", "t2"].forEach(function (k) { app.querySelector("#bp-" + k).value = X[k]; }); resetTraining(); };
    app.querySelector("#bp-random").onclick = function () {
      var st = (seed++ * 2654435761) >>> 0, r = function () { st = (st * 1664525 + 1013904223) >>> 0; return st / 4294967296; };
      PNAMES.forEach(function (k) { P[k] = Math.round((r() * 2 - 1) * 100) / 100; }); resetTraining();
    };
  }
  function resetTraining() { history = []; trained = 0; step = 0; prepare(); render(false); drawCurve(); drawTrainInfo(); }
  function stopPlay() { if (timer) { clearInterval(timer); timer = null; app.querySelector("#bp-play").textContent = "▶▶ Play all"; } }

  function render(animate) {
    var S = STEPS[step];
    if (S.sel && animate) sel = S.sel;
    app.querySelector(".bp-net").innerHTML = drawNet();
    drawExp(); drawNudge();
    Array.prototype.forEach.call(app.querySelectorAll(".bp-ph"), function (b) { b.classList.toggle("on", b.getAttribute("data-ph") === S.ph); });
    app.querySelector("#bp-prev").disabled = step === 0;
    app.querySelector("#bp-next").disabled = step === STEPS.length - 1;
    if (animate) runPulses(S.pulse);
  }

  function readHash() {
    var out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (!kv) return; var q = kv.split("="); out[decodeURIComponent(q[0])] = decodeURIComponent(q[1] || ""); });
    return out;
  }
  function setOrientation() {
    var v = app.clientWidth < 640;
    if (v !== vertical) { vertical = v; return true; }
    return false;
  }

  var hsh = readHash();
  build();
  setOrientation();
  prepare();
  if (hsh.step) step = Math.max(0, Math.min(STEPS.length - 1, parseInt(hsh.step, 10) || 0));
  if (hsh.w && PNAMES.indexOf(hsh.w) >= 0) sel = hsh.w;
  render(!!hsh.step);
  if (hsh.w && PNAMES.indexOf(hsh.w) >= 0) { sel = hsh.w; drawNudge(); app.querySelector(".bp-net").innerHTML = drawNet(); }
  drawCurve(); drawTrainInfo();
  window.addEventListener("hashchange", function () { var h = readHash(); stopPlay(); if (h.step) step = Math.max(0, Math.min(STEPS.length - 1, parseInt(h.step, 10) || 0)); if (h.w && PNAMES.indexOf(h.w) >= 0) sel = h.w; render(true); });
  window.addEventListener("resize", function () { if (setOrientation()) render(false); drawCurve(); });
  window.BackpropDemoState = function () { return { P: copy(P), X: copy(X), V: V, G: G, P1: P1, V2: V2, steps: STEPS.length }; };
  window.BackpropDemoApi = { forward: forward, backward: backward, sgd: sgd };
}
