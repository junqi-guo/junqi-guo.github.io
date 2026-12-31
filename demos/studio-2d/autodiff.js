/* Computational graphs and reverse-mode automatic differentiation, step by step.
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * Works with mouse and touch, needs no keyboard (typing an expression is optional), reads presets from the URL hash,
 * e.g. autodiff.html#ex=neuron  or  autodiff.html#expr=(x%2By)*z&vals=x:-2,y:5,z:-4&run=all
 * Grammar: + - * / ^ (or **), unary minus, parentheses, numbers, variables (letters, digits, _),
 * functions tanh exp log sin cos relu sigmoid. The same variable name is one shared node.
 */
(function () {
  "use strict";
  var FUN = {
    tanh: { f: Math.tanh, d: function (a, v) { return 1 - v * v; }, sym: "tanh" },
    exp: { f: Math.exp, d: function (a, v) { return v; }, sym: "exp" },
    log: { f: Math.log, d: function (a) { return 1 / a; }, sym: "log" },
    sin: { f: Math.sin, d: function (a) { return Math.cos(a); }, sym: "sin" },
    cos: { f: Math.cos, d: function (a) { return -Math.sin(a); }, sym: "cos" },
    relu: { f: function (a) { return a > 0 ? a : 0; }, d: function (a) { return a > 0 ? 1 : 0; }, sym: "relu" },
    sigmoid: { f: function (a) { return 1 / (1 + Math.exp(-a)); }, d: function (a, v) { return v * (1 - v); }, sym: "σ" }
  };
  var MAX_NODES = 40;

  /* ---------- parser: string → graph (array of nodes in creation order, a topological order) ---------- */
  function tokenize(src) {
    var t = [], i = 0, m;
    while (i < src.length) {
      var c = src[i];
      if (/\s/.test(c)) { i++; continue; }
      if ((m = /^(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?/.exec(src.slice(i)))) { t.push({ k: "num", v: parseFloat(m[0]) }); i += m[0].length; continue; }
      if ((m = /^[A-Za-z_][A-Za-z0-9_]*/.exec(src.slice(i)))) { t.push({ k: "id", v: m[0] }); i += m[0].length; continue; }
      if (src.slice(i, i + 2) === "**") { t.push({ k: "op", v: "^" }); i += 2; continue; }
      if ("+-*/^()".indexOf(c) >= 0) { t.push({ k: "op", v: c }); i++; continue; }
      throw new Error("Unexpected character “" + c + "”");
    }
    return t;
  }
  function parse(src) {
    var toks = tokenize(src), p = 0, nodes = [], vars = {};
    function peek(v) { return p < toks.length && toks[p].k === "op" && toks[p].v === v; }
    function add(n) { if (nodes.length >= MAX_NODES) throw new Error("Expression too long (more than " + MAX_NODES + " nodes)"); n.id = nodes.length; nodes.push(n); return n.id; }
    function expr() {
      var a = term();
      while (peek("+") || peek("-")) { var op = toks[p++].v; a = add({ op: op, args: [a, term()] }); }
      return a;
    }
    function term() {
      var a = unary();
      while (peek("*") || peek("/")) { var op = toks[p++].v; a = add({ op: op, args: [a, unary()] }); }
      return a;
    }
    function unary() { if (peek("-")) { p++; return add({ op: "neg", args: [unary()] }); } if (peek("+")) { p++; return unary(); } return power(); }
    function power() { var a = primary(); if (peek("^")) { p++; return add({ op: "^", args: [a, unary()] }); } return a; }
    function primary() {
      if (p >= toks.length) throw new Error("Unexpected end of expression");
      var t = toks[p];
      if (t.k === "num") { p++; return add({ op: "const", args: [], value: t.v }); }
      if (t.k === "id") {
        p++;
        if (peek("(")) {
          if (!FUN[t.v]) throw new Error("Unknown function “" + t.v + "”");
          p++; var a = expr(); if (!peek(")")) throw new Error("Missing “)”"); p++;
          return add({ op: t.v, args: [a] });
        }
        if (FUN[t.v]) throw new Error("“" + t.v + "” needs brackets, e.g. " + t.v + "(x)");
        if (vars[t.v] === undefined) vars[t.v] = add({ op: "var", args: [], name: t.v });
        return vars[t.v];
      }
      if (peek("(")) { p++; var e = expr(); if (!peek(")")) throw new Error("Missing “)”"); p++; return e; }
      throw new Error("Unexpected “" + t.v + "”");
    }
    if (!toks.length) throw new Error("Type an expression");
    var out = expr();
    if (p < toks.length) throw new Error("Unexpected “" + toks[p].v + "”");
    // keep only nodes the output depends on (all of them, by construction) and record the output
    var names = Object.keys(vars).sort();
    return { nodes: nodes, out: out, vars: names, varId: vars };
  }

  /* ---------- forward and backward ---------- */
  function local(n, nodes) {  // local derivatives ∂n/∂arg for each argument
    var a = n.args.map(function (i) { return nodes[i].value; }), v = n.value;
    switch (n.op) {
      case "+": return [1, 1];
      case "-": return [1, -1];
      case "*": return [a[1], a[0]];
      case "/": return [1 / a[1], -a[0] / (a[1] * a[1])];
      case "^": return [a[1] === 0 ? 0 : a[1] * Math.pow(a[0], a[1] - 1), nodes[n.args[1]].op === "const" ? 0 : (a[0] > 0 ? v * Math.log(a[0]) : a[0] === 0 && a[1] >= 0 ? 0 : NaN)];
      case "neg": return [-1];
      default: return [FUN[n.op].d(a[0], v)];
    }
  }
  // upstream gradient × local derivative; like PyTorch, ReLU passes exactly 0 where it is off (even if upstream is infinite)
  function contrib(n, d) { return n.op === "relu" && d === 0 ? 0 : n.grad * d; }
  function forward(G, env) {
    G.nodes.forEach(function (n) {
      var a = n.args.map(function (i) { return G.nodes[i].value; });
      if (n.op === "var") n.value = +env[n.name];
      else if (n.op === "const") { /* fixed */ }
      else if (n.op === "+") n.value = a[0] + a[1];
      else if (n.op === "-") n.value = a[0] - a[1];
      else if (n.op === "*") n.value = a[0] * a[1];
      else if (n.op === "/") n.value = a[0] / a[1];
      else if (n.op === "^") n.value = Math.pow(a[0], a[1]);
      else if (n.op === "neg") n.value = -a[0];
      else n.value = FUN[n.op].f(a[0]);
    });
    return G.nodes[G.out].value;
  }
  function backward(G) {
    G.nodes.forEach(function (n) { n.grad = 0; });
    G.nodes[G.out].grad = 1;
    for (var k = G.out; k >= 0; k--) {
      var n = G.nodes[k]; if (!n.args.length) continue;
      var d = local(n, G.nodes);
      for (var j = 0; j < n.args.length; j++) G.nodes[n.args[j]].grad += contrib(n, d[j]);
    }
    var g = {}; G.vars.forEach(function (v) { g[v] = G.nodes[G.varId[v]].grad; });
    return g;
  }
  function numericGrad(src, env, h) {
    h = h || 1e-5; var out = {};
    Object.keys(env).forEach(function (v) {
      var e1 = Object.assign({}, env), e2 = Object.assign({}, env); e1[v] += h; e2[v] -= h;
      var G1 = parse(src), G2 = parse(src);
      out[v] = (forward(G1, e1) - forward(G2, e2)) / (2 * h);
    });
    return out;
  }
  // layout: column = longest path from a leaf; row order follows first use
  function layout(G) {
    var col = G.nodes.map(function () { return 0; });
    G.nodes.forEach(function (n, i) { n.args.forEach(function (a) { col[i] = Math.max(col[i], col[a] + 1); }); });
    var cols = [], ncol = Math.max.apply(null, col) + 1;
    for (var c = 0; c < ncol; c++) cols.push([]);
    // order: walk from the output, depth-first, children in argument order
    var seen = {}, order = [];
    (function walk(i) { if (seen[i]) return; seen[i] = 1; G.nodes[i].args.forEach(walk); order.push(i); })(G.out);
    order.forEach(function (i) { cols[col[i]].push(i); });
    return { col: col, cols: cols };
  }

  var PRESETS = {
    sum: { label: "(x + y) · z — the classic first example", expr: "(x + y) * z", vals: { x: -2, y: 5, z: -4 } },
    neuron: { label: "One neuron: tanh(w1·x1 + w2·x2 + b)", expr: "tanh(w1*x1 + w2*x2 + b)", vals: { w1: 0.5, x1: 2, w2: -1, x2: 1, b: 0.3 } },
    shared: { label: "An input used three times: x·x + 3·x", expr: "x*x + 3*x", vals: { x: 2 } },
    loss: { label: "Squared error of a line: (w·x + b − y)²", expr: "(w*x + b - y)^2", vals: { w: 0.5, x: 3, b: 1, y: 4 } },
    sigmoid: { label: "Sigmoid neuron, written out: 1 / (1 + exp(−(w·x + b)))", expr: "1 / (1 + exp(-(w*x + b)))", vals: { w: 2, x: -1, b: 1 } },
    softplus: { label: "Softplus: log(1 + exp(a))", expr: "log(1 + exp(a))", vals: { a: 1 } },
    fitline: { label: "Train a line on three points: mean squared error", expr: "((w*1 + b - 1)^2 + (w*2 + b - 3)^2 + (w*3 + b - 4)^2) / 3", vals: { w: -0.5, b: 2 }, params: ["w", "b"], lr: 0.05 },
    fitneuron: { label: "Train a tanh neuron to output 0.8", expr: "(tanh(w*x + b) - 0.8)^2", vals: { w: -1, x: 1.5, b: 0 }, params: ["w", "b"], lr: 0.5 }
  };
  // one gradient-descent step on the chosen parameters: p ← p − lr · ∂out/∂p
  function gdStep(G, env, params, lr) {
    var loss = forward(G, env), g = backward(G), next = Object.assign({}, env);
    params.forEach(function (v) { next[v] = env[v] - lr * g[v]; });
    return { loss: loss, grad: g, env: next };
  }

  var API = { gdStep: gdStep, contrib: contrib, parse: parse, forward: forward, backward: backward, local: local, numericGrad: numericGrad, layout: layout, PRESETS: PRESETS, FUN: FUN };
  if (typeof module !== "undefined" && module.exports) { module.exports = API; return; }
  window.AutodiffApi = API;   // also used by adstep.js (04-X1)

  /* ---------- the page ---------- */
  var SVGNS = "http://www.w3.org/2000/svg";
  function readHash() {
    var out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (!kv) return; var i = kv.indexOf("="); out[decodeURIComponent(i < 0 ? kv : kv.slice(0, i))] = decodeURIComponent(i < 0 ? "" : kv.slice(i + 1)); });
    return out;
  }
  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e;
  }
  function sv(tag, attrs, parent, text) {
    var e = document.createElementNS(SVGNS, tag); for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; if (parent) parent.appendChild(e); return e;
  }
  function fmt(v) {
    if (v === undefined) return "";
    if (!isFinite(v)) return String(v);
    var a = Math.abs(v);
    if (a < 1e-12) return "0";
    if (a < 1e-3 || a >= 1e5) return v.toExponential(2);
    if (Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v));
    return String(+v.toFixed(4));
  }
  var OPSYM = { "+": "+", "-": "−", "*": "×", "/": "÷", "^": "^", neg: "−( )" };

  window.AutodiffDemo = function () {
    var hash = readHash(), root = document.getElementById("app");
    var S = { src: "", G: null, env: {}, names: [], fwd: 0, bwd: 0, ops: [], log: [], timer: null, err: "" };

    var top = el("div", { "class": "ad-top" }, root);
    var r1 = el("div", { "class": "s2d-row" }, top); el("label", { "class": "s2d-label", "for": "a-pre" }, r1, "Example");
    var sel = el("select", { id: "a-pre" }, r1);
    Object.keys(PRESETS).forEach(function (k) { el("option", { value: k }, sel, PRESETS[k].label); });
    el("option", { value: "own" }, sel, "Your own expression…");
    var r2 = el("div", { "class": "s2d-row" }, top); el("label", { "class": "s2d-label", "for": "a-expr" }, r2, "Expression");
    var inp = el("input", { id: "a-expr", type: "text", spellcheck: "false", autocomplete: "off", "class": "ad-expr" }, r2);
    var bUse = el("button", { type: "button" }, r2, "Build graph");
    var errBox = el("div", { "class": "ad-err", role: "alert" }, top);
    el("div", { "class": "s2d-hint" }, top, "Allowed: + − * / ^, brackets, numbers, variable names, and tanh exp log sin cos relu sigmoid.");
    var varsBox = el("div", { "class": "ad-vars" }, top);
    var rb = el("div", { "class": "s2d-row" }, top);
    var bF = el("button", { type: "button", "class": "ad-f" }, rb, "Forward: next node");
    var bB = el("button", { type: "button", "class": "ad-b" }, rb, "Backward: next node");
    var bAll = el("button", { type: "button" }, rb, "Run all");
    var bRe = el("button", { type: "button" }, rb, "Reset");
    var bNum = el("button", { type: "button" }, rb, "Check numerically");
    var status = el("div", { "class": "s2d-stats", "aria-live": "polite" }, top);
    var gwrap = el("div", { "class": "ad-graph" }, root);
    var svg = sv("svg", { role: "img", "aria-label": "Computational graph" }, gwrap);
    el("div", { "class": "s2d-hint" }, root, "Blue: values from the forward pass. Red: gradients ∂out/∂node from the backward pass. Orange edges: the node being processed, labelled with its local derivative.");
    var tBox = el("div", { "class": "s2d-panel ad-train" }, root);
    el("div", { "class": "ad-th" }, tBox, "Train: use the gradients to make out smaller (gradient descent)");
    var tRow1 = el("div", { "class": "s2d-row" }, tBox); el("span", { "class": "s2d-label" }, tRow1, "Parameters");
    var tParams = el("span", { "class": "ad-tparams" }, tRow1);
    var tRow2 = el("div", { "class": "s2d-row" }, tBox); el("label", { "class": "s2d-label", "for": "a-lr" }, tRow2, "Learning rate");
    var tLr = el("input", { id: "a-lr", type: "number", step: "0.01", min: "0", value: "0.1", "class": "ad-numin" }, tRow2);
    var bT1 = el("button", { type: "button" }, tRow2, "1 step");
    var bT20 = el("button", { type: "button" }, tRow2, "20 steps");
    var bTU = el("button", { type: "button" }, tRow2, "Back to start values");
    var tCan = el("canvas", { "class": "ad-tcurve", width: "560", height: "150", "aria-label": "Loss (out) after each training step" }, tBox);
    var tMsg = el("div", { "class": "s2d-stats" }, tBox);
    var panel = el("div", { "class": "s2d-panel ad-log" }, root);
    var T = { params: [], start: null, hist: [] };
    function setupTraining(params, lr) {
      tParams.textContent = ""; T.hist = []; T.start = Object.assign({}, S.env);
      var def = params || S.G.vars.filter(function (v) { return /^(w|b)/.test(v); });
      T.params = def.slice();
      S.G.vars.forEach(function (v) {
        var lab = el("label", { "class": "ad-tchk" }, tParams);
        var cb = el("input", { type: "checkbox" }, lab); cb.checked = T.params.indexOf(v) >= 0;
        lab.appendChild(document.createTextNode(" " + v));
        cb.addEventListener("change", function () { T.params = S.G.vars.filter(function (u) { return u === v ? cb.checked : T.params.indexOf(u) >= 0; }); });
      });
      if (lr) tLr.value = String(lr);
      drawTrain();
    }
    function train(n) {
      stop(); var lr = +tLr.value;
      if (!T.params.length) { tMsg.textContent = "Tick at least one parameter to train."; return; }
      if (!(lr > 0)) { tMsg.textContent = "Choose a learning rate above 0."; return; }
      for (var i = 0; i < n; i++) {
        var r = gdStep(parse(S.src), S.env, T.params, lr);
        if (!T.hist.length) T.hist.push(r.loss);
        S.env = r.env;
        var G2 = parse(S.src); T.hist.push(forward(G2, S.env));
        if (!isFinite(T.hist[T.hist.length - 1])) break;
      }
      makeVarInputs(); S.fwd = S.ops.length; S.bwd = S.ops.length + 1; recompute(); draw(); drawTrain();
    }
    function drawTrain() {
      var c = tCan, ctx = c.getContext("2d"), W = c.width = Math.max(300, Math.min(900, tBox.clientWidth - 24)), H = c.height;
      ctx.clearRect(0, 0, W, H); ctx.font = "11px system-ui,sans-serif"; ctx.fillStyle = "#52606d";
      var h = T.hist.filter(isFinite);
      if (h.length < 2) { ctx.fillText("Press 1 step or 20 steps: the curve shows out (the loss) after every step.", 8, H / 2); tMsg.textContent = T.params.length ? "Training changes: " + T.params.join(", ") + "." : ""; return; }
      var mx = Math.max.apply(null, h), mn = Math.min(0, Math.min.apply(null, h)), L = 40, R = W - 8, Tp = 8, B = H - 20;
      ctx.strokeStyle = "#cbd2d9"; ctx.beginPath(); ctx.moveTo(L, Tp); ctx.lineTo(L, B); ctx.lineTo(R, B); ctx.stroke();
      ctx.fillText(fmt(mx), 2, Tp + 8); ctx.fillText(fmt(mn), 2, B); ctx.fillText("step", R - 26, H - 4); ctx.fillText(String(T.hist.length - 1), L + 2, H - 4);
      ctx.strokeStyle = "#c0392b"; ctx.lineWidth = 2; ctx.beginPath();
      T.hist.forEach(function (v, i) { if (!isFinite(v)) return; var x = L + (R - L) * i / Math.max(1, T.hist.length - 1), y = B - (B - Tp) * (v - mn) / ((mx - mn) || 1); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.stroke(); ctx.lineWidth = 1;
      var last = T.hist[T.hist.length - 1];
      tMsg.textContent = "After " + (T.hist.length - 1) + " steps: out = " + fmt(last) + " (started at " + fmt(T.hist[0]) + ").  " + T.params.map(function (v) { return v + " = " + fmt(S.env[v]); }).join(",  ") +
        (isFinite(last) && last > T.hist[0] ? "  — out went up: the learning rate is too large." : "");
    }
    bT1.addEventListener("click", function () { train(1); });
    bT20.addEventListener("click", function () { train(20); });
    bTU.addEventListener("click", function () { if (T.start) { S.env = Object.assign({}, T.start); T.hist = []; makeVarInputs(); reset(); drawTrain(); } });
    var numBox = el("div", { "class": "s2d-stats ad-num" }, root);

    function build(src, vals) {
      stop();
      var G;
      try { G = parse(src); } catch (e) { S.err = e.message; errBox.textContent = e.message; return false; }
      S.err = ""; errBox.textContent = "";
      S.src = src; S.G = G; inp.value = src;
      var env = {}; G.vars.forEach(function (v) { env[v] = vals && vals[v] !== undefined ? +vals[v] : (S.env[v] !== undefined ? S.env[v] : 1); });
      S.env = env; S.ops = G.nodes.filter(function (n) { return n.args.length; }).map(function (n) { return n.id; });
      makeVarInputs(); reset(); numBox.textContent = ""; setupTraining(S.trainParams, S.trainLr); S.trainParams = null; S.trainLr = null; return true;
    }
    function makeVarInputs() {
      varsBox.textContent = "";
      S.G.vars.forEach(function (v) {
        var r = el("div", { "class": "s2d-row s2d-ctrl ad-var" }, varsBox);
        el("label", { "class": "s2d-label", "for": "v-" + v }, r, v);
        var rg = el("input", { type: "range", min: "-5", max: "5", step: "0.1", value: String(Math.max(-5, Math.min(5, S.env[v]))), "aria-label": v + " slider" }, r);
        var num = el("input", { id: "v-" + v, type: "number", step: "0.1", value: String(S.env[v]), "class": "ad-numin" }, r);
        rg.addEventListener("input", function () { num.value = rg.value; setVar(v, +rg.value); });
        num.addEventListener("input", function () { if (num.value !== "" && isFinite(+num.value)) { rg.value = num.value; setVar(v, +num.value); } });
      });
    }
    function setVar(v, x) { S.env[v] = x; recompute(); numBox.textContent = ""; draw(); T.hist = []; T.start = Object.assign({}, S.env); drawTrain(); }
    function reset() { stop(); S.fwd = 0; S.bwd = 0; recompute(); draw(); }
    function recompute() {
      var G = S.G; forward(G, S.env);
      // replay the visible backward steps so gradients shown match the current values
      G.nodes.forEach(function (n) { n.grad = 0; n.shownGrad = false; });
      S.log = [];
      for (var i = 0; i < S.fwd; i++) {
        var n = G.nodes[S.ops[i]];
        S.log.push(name(n) + " = " + exprText(n) + " = " + fmt(n.value));
      }
      if (S.bwd > 0) { G.nodes[G.out].grad = 1; G.nodes[G.out].shownGrad = true; S.log.push("Backward pass starts: ∂out/∂" + name(G.nodes[G.out]) + " = 1"); }
      for (var k = 0; k < S.bwd - 1; k++) {
        var m = G.nodes[S.ops[S.ops.length - 1 - k]], d = local(m, G.nodes);
        for (var j = 0; j < m.args.length; j++) {
          var c = G.nodes[m.args[j]], before = c.grad, inc = contrib(m, d[j]);
          c.grad += inc; c.shownGrad = true;
          if (c.op !== "const") S.log.push("∂out/∂" + name(c) + " += ∂out/∂" + name(m) + " · ∂" + name(m) + "/∂" + name(c) + " = " + fmt(m.grad) + " · " + fmt(d[j]) + " = " + fmt(inc) + (before !== 0 ? "   (total " + fmt(c.grad) + ")" : ""));
        }
      }
    }
    function name(n) {
      if (n.op === "var") return n.name;
      if (n.op === "const") return fmt(n.value);
      if (n.id === S.G.out) return "out";
      var k = S.ops.indexOf(n.id); return "v" + (k + 1);
    }
    function exprText(n) {
      var a = n.args.map(function (i) { return name(S.G.nodes[i]); });
      if (n.op === "neg") return "−" + a[0];
      if (OPSYM[n.op]) return a[0] + " " + OPSYM[n.op] + " " + a[1];
      return FUN[n.op].sym + "(" + a[0] + ")";
    }
    function phase() { return S.fwd < S.ops.length ? "fwd" : S.bwd <= S.ops.length ? "bwd" : "done"; }
    function stepF() { if (S.fwd < S.ops.length) { S.fwd++; recompute(); } }
    function stepB() { if (S.fwd < S.ops.length) { stepF(); return; } if (S.bwd <= S.ops.length) { S.bwd++; recompute(); } }
    function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; bAll.textContent = "Run all"; } }
    bF.addEventListener("click", function () { stop(); stepF(); draw(); });
    bB.addEventListener("click", function () { stop(); stepB(); draw(); });
    bAll.addEventListener("click", function () {
      if (S.timer) { stop(); return; }
      if (phase() === "done") { S.fwd = 0; S.bwd = 0; recompute(); }
      bAll.textContent = "Pause";
      S.timer = setInterval(function () { stepB(); draw(); if (phase() === "done") stop(); }, 550);
    });
    bRe.addEventListener("click", reset);
    bNum.addEventListener("click", function () {
      var num = numericGrad(S.src, S.env), G = parse(S.src); forward(G, S.env); var ad = backward(G);
      numBox.textContent = "";
      el("div", {}, numBox, "Numerical check, (f(v + h) − f(v − h)) / 2h with h = 0.00001:");
      S.G.vars.forEach(function (v) {
        el("div", {}, numBox, v + ":  backprop " + fmt(ad[v]) + "   numerical " + fmt(num[v]) + "   difference " + (isFinite(ad[v] - num[v]) ? Math.abs(ad[v] - num[v]).toExponential(1) : "—"));
      });
    });
    sel.addEventListener("change", function () { if (sel.value === "own") { inp.focus(); return; } var P = PRESETS[sel.value]; S.trainParams = P.params; S.trainLr = P.lr; build(P.expr, P.vals); });
    bUse.addEventListener("click", function () { sel.value = "own"; build(inp.value, null); });
    inp.addEventListener("keydown", function (e) { if (e.key === "Enter") { sel.value = "own"; build(inp.value, null); } });

    function draw() {
      var G = S.G; if (!G) return;
      var L = layout(G), W = 124, H = 58, GX = 184, GY = 80, pad = 12, labels = [];
      var maxRows = Math.max.apply(null, L.cols.map(function (c) { return c.length; }));
      var width = pad * 2 + (L.cols.length - 1) * GX + W, height = pad * 2 + (maxRows - 1) * GY + H + 16;
      svg.setAttribute("viewBox", "0 0 " + width + " " + height);
      svg.style.maxWidth = width * 1.15 + "px"; svg.style.minWidth = Math.min(width, width * 0.62) + "px";
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      sv("defs", {}, svg).innerHTML = '<marker id="ah" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#9aa5b1"/></marker><marker id="ah2" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#e67e22"/></marker>';
      var pos = {};
      L.cols.forEach(function (c, ci) {
        var off = (maxRows - c.length) * GY / 2;
        c.forEach(function (id, ri) { pos[id] = [pad + ci * GX, pad + 8 + off + ri * GY]; });
      });
      var ph = phase(), fDone = {}, cur = -1, bcur = -1;
      for (var i = 0; i < S.fwd; i++) fDone[S.ops[i]] = 1;
      if (ph === "fwd" && S.fwd > 0) cur = S.ops[S.fwd - 1];
      if (S.bwd >= 2) bcur = S.ops[S.ops.length - (S.bwd - 1)];
      var nextB = (ph === "bwd" && S.bwd >= 1 && S.bwd <= S.ops.length) ? S.ops[S.ops.length - S.bwd] : -1;
      // edges
      G.nodes.forEach(function (n) {
        var d = n.args.length ? local(n, G.nodes) : [];
        n.args.forEach(function (a, j) {
          var p0 = pos[a], p1 = pos[n.id], hot = n.id === bcur;
          var x0 = p0[0] + W, y0 = p0[1] + H / 2, x1 = p1[0], y1 = p1[1] + H / 2 + (n.args.length === 2 ? (j ? 9 : -9) : 0);
          var mx = (x0 + x1) / 2;
          sv("path", { d: "M" + x0 + "," + y0 + " C" + mx + "," + y0 + " " + mx + "," + y1 + " " + x1 + "," + y1, fill: "none", stroke: hot ? "#e67e22" : "#9aa5b1", "stroke-width": hot ? 2.6 : 1.4, "marker-end": hot ? "url(#ah2)" : "url(#ah)" }, svg);
          if (hot) {
            labels.push([x0 + (x1 - x0) * 0.5, y0 + (y1 - y0) * 0.5 - 4, "local " + fmt(d[j])]);
          }
        });
      });
      // nodes
      G.nodes.forEach(function (n) {
        var p = pos[n.id], isLeaf = !n.args.length, known = isLeaf || fDone[n.id];
        var stroke = n.id === cur ? "#2563eb" : n.id === bcur ? "#e67e22" : n.id === nextB ? "#c0392b" : "#52606d";
        var sw = (n.id === cur || n.id === bcur) ? 2.8 : 1.2;
        var fill = n.op === "var" ? "#eef6ff" : n.op === "const" ? "#f5f7fa" : "#fff";
        var g = sv("g", {}, svg);
        sv("rect", { x: p[0], y: p[1], width: W, height: H, rx: 7, fill: fill, stroke: stroke, "stroke-width": sw }, g);
        var title = n.op === "var" ? n.name : n.op === "const" ? "constant" : name(n) + " = " + exprText(n);
        if (title.length > 18) title = name(n) + " = " + (OPSYM[n.op] ? (n.op === "neg" ? "−a" : "a " + OPSYM[n.op] + " b") : FUN[n.op].sym + "(a)");
        sv("text", { x: p[0] + W / 2, y: p[1] + 16, "text-anchor": "middle", "font-size": 12.5, "font-weight": 600, fill: "#1f2933" }, g, title);
        sv("text", { x: p[0] + W / 2, y: p[1] + 33, "text-anchor": "middle", "font-size": 12, fill: "#1d4ed8" }, g, known ? "value " + fmt(n.value) : "value ?");
        if (n.op !== "const") sv("text", { x: p[0] + W / 2, y: p[1] + 49, "text-anchor": "middle", "font-size": 12, fill: "#c0392b" }, g, n.shownGrad ? "grad " + fmt(n.grad) : "grad ?");
      });
      labels.forEach(function (l, i) {
        for (var q = 0; q < i; q++) if (Math.abs(labels[q][0] - l[0]) < 60 && Math.abs(labels[q][1] - l[1]) < 17) l[1] = labels[q][1] + 18;
        var w = 8 + 6.4 * l[2].length;
        sv("rect", { x: l[0] - w / 2, y: l[1] - 12, width: w, height: 16, rx: 3, fill: "#fff3e0", stroke: "#e67e22", "stroke-width": 0.8 }, svg);
        sv("text", { x: l[0], y: l[1], "text-anchor": "middle", "font-size": 11, fill: "#a04000" }, svg, l[2]);
      });
      // status
      var msg;
      if (ph === "fwd") msg = S.fwd === 0 ? "Forward pass: inputs are known. Press Forward to compute the first node." : "Forward pass: " + S.fwd + " of " + S.ops.length + " nodes computed.";
      else if (ph === "bwd") msg = S.bwd === 0 ? "Forward pass done: out = " + fmt(G.nodes[G.out].value) + ". Press Backward to start with ∂out/∂out = 1." : "Backward pass: " + (S.bwd - 1) + " of " + S.ops.length + " nodes passed their gradient back.";
      else {
        msg = "Done. out = " + fmt(G.nodes[G.out].value) + ";  " + G.vars.map(function (v) { return "∂out/∂" + v + " = " + fmt(G.nodes[G.varId[v]].grad); }).join(",  ");
      }
      status.textContent = msg;
      bF.disabled = ph !== "fwd"; bB.disabled = ph === "done";
      panel.textContent = S.log.length ? S.log.join("\n") : "Each step is written out here.";
    }

    var start = PRESETS[hash.ex] ? hash.ex : null;
    var vals = null;
    if (hash.vals) { vals = {}; hash.vals.split(",").forEach(function (kv) { var p = kv.split(":"); if (p.length === 2 && isFinite(+p[1])) vals[p[0]] = +p[1]; }); }
    if (hash.expr) { sel.value = "own"; if (!build(hash.expr, vals)) build(PRESETS.sum.expr, PRESETS.sum.vals); }
    else { var key = start || "sum"; sel.value = key; S.trainParams = PRESETS[key].params; S.trainLr = PRESETS[key].lr; build(PRESETS[key].expr, Object.assign({}, PRESETS[key].vals, vals || {})); }
    if (hash.run === "fwd") { while (S.fwd < S.ops.length) stepF(); draw(); }
    if (hash.run === "all") { while (phase() !== "done") stepB(); draw(); }
    if (hash.lr && +hash.lr > 0) tLr.value = hash.lr;
    if (hash.train && +hash.train > 0) train(Math.min(500, +hash.train));
    window.autodiffDemo = { state: S, API: API };
    window.addEventListener("hashchange", function () { location.reload(); });
  };
})();
