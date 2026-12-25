/* "Click to add points" frame for the studio's classifier demos.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * Works with mouse and touch, needs no keyboard, and reads presets from the URL hash,
 * e.g. index.html#data=moons&k=5 (every control id can be set this way).
 * World coordinates run from -5 to 5 on both axes (y points up).
 */
(function () {
  "use strict";
  var GRID = 125;            // decision regions are evaluated on a GRID x GRID raster
  var SIZE = 500;            // canvas pixels (scaled down by CSS on narrow screens)

  /* ---------- seeded data sets ---------- */
  function rng(seed) { return window.StudioModels.rng(seed); }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function blob(r, X, y, n, cx, cy, s, c) { for (var i = 0; i < n; i++) { X.push([cx + s * gauss(r), cy + s * gauss(r)]); y.push(c); } }
  var PRESETS = {
    blobs: { label: "Two groups", make: function (r, X, y) { blob(r, X, y, 20, -2, -1.5, 0.8, 0); blob(r, X, y, 20, 2, 1.5, 0.8, 1); } },
    overlap: { label: "Overlapping groups", make: function (r, X, y) { blob(r, X, y, 30, -1, -0.8, 1.3, 0); blob(r, X, y, 30, 1, 0.8, 1.3, 1); } },
    outlier: { label: "Two groups + an outlier", make: function (r, X, y) { blob(r, X, y, 20, -2, -1.5, 0.7, 0); blob(r, X, y, 20, 2, 1.5, 0.7, 1); X.push([1.6, 0.9]); y.push(0); } },
    xor: { label: "XOR (four corners)", make: function (r, X, y) {
      for (var i = 0; i < 60; i++) { var a = (r() * 2 - 1) * 4.2, b = (r() * 2 - 1) * 4.2; if (Math.abs(a) < 0.3 || Math.abs(b) < 0.3) { i--; continue; } X.push([a, b]); y.push(a * b > 0 ? 1 : 0); } } },
    circles: { label: "Ring around a centre", make: function (r, X, y) {
      for (var i = 0; i < 60; i++) { var t = 2 * Math.PI * r(), inner = i % 2 === 0, rad = (inner ? 1.2 : 3.4) + 0.35 * gauss(r); X.push([rad * Math.cos(t), rad * Math.sin(t)]); y.push(inner ? 1 : 0); } } },
    moons: { label: "Two moons", make: function (r, X, y) {
      for (var i = 0; i < 70; i++) { var t = Math.PI * r(), c = i % 2, x = c ? 1 - Math.cos(t) : Math.cos(t), z = c ? 0.5 - Math.sin(t) : Math.sin(t);
        X.push([2.8 * (x - 0.5) + 0.62 * gauss(r), 2.8 * (z - 0.25) + 0.62 * gauss(r)]); y.push(c); } } },
    blobs3: { label: "Three groups", make: function (r, X, y) { blob(r, X, y, 18, -2.2, 2, 1, 0); blob(r, X, y, 18, 2.2, 1.6, 1, 1); blob(r, X, y, 18, 0, -2.2, 1, 2); } },
    noisy3: { label: "Three groups, noisy", make: function (r, X, y) { blob(r, X, y, 25, -1.6, 1.2, 1.5, 0); blob(r, X, y, 25, 1.6, 1.2, 1.5, 1); blob(r, X, y, 25, 0, -1.6, 1.5, 2); } },
    empty: { label: "Empty — add your own", make: function () {} },
  };

  function readHash() {
    var out = {}, h = (location.hash || "").replace(/^#/, "");
    h.split("&").forEach(function (kv) { if (!kv) return; var p = kv.split("="); out[decodeURIComponent(p[0])] = decodeURIComponent(p[1] || ""); });
    return out;
  }

  function el(tag, attrs, parent, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  /* ---------- marching squares: line segments where a grid of values crosses `level` ---------- */
  function contour(v, n, level) {
    var seg = [];
    function lerp(a, b) { return (level - a) / (b - a); }
    for (var i = 0; i < n - 1; i++) for (var j = 0; j < n - 1; j++) {
      var a = v[i * n + j], b = v[i * n + j + 1], c = v[(i + 1) * n + j + 1], d = v[(i + 1) * n + j];
      var pts = [];
      if ((a > level) !== (b > level)) pts.push([j + lerp(a, b), i]);
      if ((b > level) !== (c > level)) pts.push([j + 1, i + lerp(b, c)]);
      if ((d > level) !== (c > level)) pts.push([j + lerp(d, c), i + 1]);
      if ((a > level) !== (d > level)) pts.push([j, i + lerp(a, d)]);
      if (pts.length === 2) seg.push(pts);
      else if (pts.length === 4) { seg.push([pts[0], pts[1]]); seg.push([pts[2], pts[3]]); }
    }
    return seg;
  }

  /* ---------- the frame ---------- */
  window.StudioFrame = function (cfg) {
    var hash = readHash();
    var root = cfg.root || document.getElementById("app");
    var classes = cfg.classes;
    var state = { X: [], y: [], history: [], cls: 0, params: {}, query: cfg.query ? cfg.query.slice() : null, dragging: false };

    var wrap = el("div", { "class": "s2d" }, root);
    var left = el("div", { "class": "s2d-left" }, wrap);
    var canvas = el("canvas", { width: SIZE, height: SIZE, "class": "s2d-canvas", "aria-label": "Data plane: tap or click to add a point" }, left);
    var hint = el("div", { "class": "s2d-hint" }, left, cfg.hint || "Tap or click to add a point of the selected class.");
    var side = el("div", { "class": "s2d-side" }, wrap);
    var ctx = canvas.getContext("2d");

    // class buttons
    var cb = el("div", { "class": "s2d-row" }, side);
    el("span", { "class": "s2d-label" }, cb, "Adds:");
    var clsBtns = classes.map(function (c, i) {
      var b = el("button", { type: "button", "class": "s2d-cls" }, cb);
      el("span", { "class": "s2d-dot", style: "background:" + c.color }, b);
      b.appendChild(document.createTextNode(" " + c.name));
      b.addEventListener("click", function () { state.cls = i; clsBtns.forEach(function (x, k) { x.classList.toggle("on", k === i); }); });
      return b;
    });
    clsBtns[0].classList.add("on");

    // data presets
    var dr = el("div", { "class": "s2d-row" }, side);
    el("label", { "class": "s2d-label", "for": "s2d-data" }, dr, "Data:");
    var sel = el("select", { id: "s2d-data" }, dr);
    cfg.presets.forEach(function (k) { el("option", { value: k }, sel, PRESETS[k].label); });
    sel.value = cfg.presets.indexOf(hash.data) >= 0 ? hash.data : cfg.presets[0];
    sel.addEventListener("change", function () { loadPreset(sel.value); });

    // controls
    var ctrlEls = {};
    cfg.controls.forEach(function (c) {
      var row = el("div", { "class": "s2d-row s2d-ctrl" }, side);
      var lab = el("label", { "class": "s2d-label", "for": "s2d-" + c.id }, row, c.label);
      var input, out;
      if (c.type === "select") {
        input = el("select", { id: "s2d-" + c.id }, row);
        c.options.forEach(function (o) { el("option", { value: o[0] }, input, o[1]); });
        input.value = hash[c.id] != null ? hash[c.id] : c.value;
        state.params[c.id] = input.value;
      } else if (c.type === "check") {
        input = el("input", { id: "s2d-" + c.id, type: "checkbox" }, row);
        input.checked = hash[c.id] != null ? hash[c.id] === "1" || hash[c.id] === "true" : !!c.value;
        state.params[c.id] = input.checked;
      } else {   // range; type "log" means the slider holds log10 of the value
        var v0 = hash[c.id] != null ? parseFloat(hash[c.id]) : c.value;
        var sv = c.type === "log" ? Math.log10(v0) : v0;
        input = el("input", { id: "s2d-" + c.id, type: "range", min: c.min, max: c.max, step: c.step }, row);
        input.value = sv;
        out = el("output", { "class": "s2d-val" }, row);
        state.params[c.id] = v0;
      }
      function read() {
        if (c.type === "select") state.params[c.id] = input.value;
        else if (c.type === "check") state.params[c.id] = input.checked;
        else state.params[c.id] = c.type === "log" ? Math.pow(10, parseFloat(input.value)) : parseFloat(input.value);
        if (out) out.textContent = c.fmt ? c.fmt(state.params[c.id]) : String(state.params[c.id]);
      }
      read();
      input.addEventListener("input", function () { read(); update(); });
      input.addEventListener("change", function () { read(); update(); });
      ctrlEls[c.id] = { row: row, input: input, lab: lab };
    });

    // action buttons
    var ar = el("div", { "class": "s2d-row" }, side);
    var undo = el("button", { type: "button" }, ar, "Undo");
    var clear = el("button", { type: "button" }, ar, "Clear all");
    var reset = el("button", { type: "button" }, ar, "Reset data");
    undo.addEventListener("click", function () { if (!state.history.length) return; var h = state.history.pop(); state.X = h.X; state.y = h.y; update(); });
    clear.addEventListener("click", function () { snapshot(); state.X = []; state.y = []; update(); });
    reset.addEventListener("click", function () { loadPreset(sel.value); });

    var stats = el("div", { "class": "s2d-stats", "aria-live": "polite" }, side);
    var panel = cfg.panel ? el("pre", { "class": "s2d-panel" }, side) : null;

    function snapshot() { state.history.push({ X: state.X.slice(), y: state.y.slice() }); if (state.history.length > 50) state.history.shift(); }
    function loadPreset(name) {
      var X = [], y = [], r = rng(11 + name.length * 7);
      PRESETS[name].make(r, X, y);
      state.X = X.map(function (p) { return [Math.round(p[0] * 1000) / 1000, Math.round(p[1] * 1000) / 1000]; });
      state.y = y; state.history = [];
      update();
    }

    // world <-> pixel
    function toPx(p) { return [(p[0] + 5) / 10 * SIZE, (5 - p[1]) / 10 * SIZE]; }
    function fromEvent(e) {
      var r = canvas.getBoundingClientRect();
      return [((e.clientX - r.left) / r.width) * 10 - 5, 5 - ((e.clientY - r.top) / r.height) * 10];
    }

    canvas.addEventListener("pointerdown", function (e) {
      e.preventDefault();
      var w = fromEvent(e);
      if (state.query) {
        var d = Math.hypot(w[0] - state.query[0], w[1] - state.query[1]);
        if (d < 0.45) { state.dragging = true; canvas.setPointerCapture(e.pointerId); return; }
      }
      if (Math.abs(w[0]) > 4.95 || Math.abs(w[1]) > 4.95) return;
      snapshot();
      state.X.push([Math.round(w[0] * 1000) / 1000, Math.round(w[1] * 1000) / 1000]);
      state.y.push(state.cls);
      update();
    });
    canvas.addEventListener("pointermove", function (e) {
      if (!state.dragging) return;
      var w = fromEvent(e);
      state.query = [Math.max(-4.9, Math.min(4.9, w[0])), Math.max(-4.9, Math.min(4.9, w[1]))];
      schedule(false);
    });
    function endDrag() { state.dragging = false; }
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    var model = null, raf = 0, needTrain = true;
    function update() { needTrain = true; schedule(true); }
    function schedule() { if (!raf) raf = requestAnimationFrame(frame); }

    var off = document.createElement("canvas"); off.width = off.height = GRID;
    var octx = off.getContext("2d"), img = octx.createImageData(GRID, GRID);
    var cache = null;   // per-cell probabilities, reused while only the query point moves

    function frame() {
      raf = 0;
      if (cfg.onParams) cfg.onParams(state.params, ctrlEls);
      if (needTrain) {
        model = cfg.makeModel(state.params);
        model.train(state.X, state.y, classes.length, state.params);
        cache = [];
        for (var i = 0; i < GRID; i++) for (var j = 0; j < GRID; j++) {
          var p = [-5 + 10 * (j + 0.5) / GRID, 5 - 10 * (i + 0.5) / GRID];
          cache.push(state.X.length ? model.predict(p) : null);
        }
        paintRegions();
        needTrain = false;
      }
      draw();
    }

    function paintRegions() {
      var soft = cfg.soft ? cfg.soft(state.params) : false;
      for (var k = 0; k < cache.length; k++) {
        var q = cache[k], rgb = [246, 246, 246];
        if (q) {
          if (soft) { rgb = [0, 0, 0]; for (var c = 0; c < classes.length; c++) for (var t = 0; t < 3; t++) rgb[t] += q[c] * classes[c].light[t]; }
          else rgb = classes[window.StudioModels.argmax(q)].light;
          var s = 0; for (var c2 = 0; c2 < q.length; c2++) s += q[c2];
          if (s === 0) rgb = [246, 246, 246];
        }
        img.data[4 * k] = rgb[0]; img.data[4 * k + 1] = rgb[1]; img.data[4 * k + 2] = rgb[2]; img.data[4 * k + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
    }

    function draw() {
      ctx.imageSmoothingEnabled = !!(cfg.soft && cfg.soft(state.params));
      ctx.drawImage(off, 0, 0, SIZE, SIZE);
      // axes
      ctx.strokeStyle = "rgba(0,0,0,0.25)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, SIZE / 2); ctx.lineTo(SIZE, SIZE / 2); ctx.moveTo(SIZE / 2, 0); ctx.lineTo(SIZE / 2, SIZE); ctx.stroke();
      ctx.fillStyle = "rgba(0,0,0,0.45)"; ctx.font = "12px sans-serif";
      ctx.fillText("x₁", SIZE - 18, SIZE / 2 - 6); ctx.fillText("x₂", SIZE / 2 + 6, 14);
      if (cfg.underlay) cfg.underlay(ctx, model, state, helpers);
      for (var i = 0; i < state.X.length; i++) {
        var p = toPx(state.X[i]);
        ctx.beginPath(); ctx.arc(p[0], p[1], 5.5, 0, 2 * Math.PI);
        ctx.fillStyle = classes[state.y[i]].color; ctx.fill();
        ctx.lineWidth = 1.2; ctx.strokeStyle = "#222"; ctx.stroke();
      }
      if (cfg.overlay) cfg.overlay(ctx, model, state, helpers);
      stats.innerHTML = cfg.stats ? cfg.stats(model, state) : "";
      if (panel) panel.textContent = cfg.panel(model, state);
    }

    var helpers = {
      toPx: toPx, SIZE: SIZE, GRID: GRID, contour: contour,
      gridValues: function (fn) {   // evaluate fn on the raster, rows from top to bottom
        var v = new Float64Array(GRID * GRID);
        for (var i = 0; i < GRID; i++) for (var j = 0; j < GRID; j++) v[i * GRID + j] = fn([-5 + 10 * (j + 0.5) / GRID, 5 - 10 * (i + 0.5) / GRID]);
        return v;
      },
      drawContour: function (v, level, style, width, dash) {
        var segs = contour(v, GRID, level), s = SIZE / GRID;
        ctx.save(); ctx.strokeStyle = style; ctx.lineWidth = width; ctx.setLineDash(dash || []);
        ctx.beginPath();
        segs.forEach(function (g) { ctx.moveTo((g[0][0] + 0.5) * s, (g[0][1] + 0.5) * s); ctx.lineTo((g[1][0] + 0.5) * s, (g[1][1] + 0.5) * s); });
        ctx.stroke(); ctx.restore();
      },
      classes: classes,
    };

    loadPreset(sel.value);
    window.addEventListener("hashchange", function () { location.reload(); });
    // for automated tests from the browser console
    window.studio2d = { state: state, model: function () { return model; }, update: update, PRESETS: PRESETS, loadPreset: loadPreset };
  };
})();
