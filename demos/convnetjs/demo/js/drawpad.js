/* Draw-a-digit pad for the ConvNetJS MNIST demo.
 * Self-written for the Hands-on AI & STEM Teaching Studio (not part of ConvNetJS). Licence: MIT.
 * It reads the page's global `net` (the network being trained) and never changes it.
 *
 * Pre-processing follows how MNIST digits were prepared: the drawn strokes are cropped to their
 * bounding box, area-averaged down so the longer side is 20 px, placed in a 28 x 28 image with the centre of
 * mass in the middle, then fed to the network exactly like the demo's validation images: the whole
 * 28 x 28 image with values in [-0.5, 0.5], no cropping. (The demo trains without position
 * augmentation, so the network is sensitive to shifts; cropping would move the digit by 2-4 px.)
 */
(function () {
  var SIZE = 280, PEN = 22;

  function el(tag, attrs, parent) {
    var e = document.createElement(tag);
    for (var k in attrs) { if (k === "text") e.textContent = attrs[k]; else e.setAttribute(k, attrs[k]); }
    if (parent) parent.appendChild(e);
    return e;
  }

  function build() {
    var anchor = null, heads = document.getElementsByTagName("h1");
    for (var i = 0; i < heads.length; i++) if (/Instantiate a Network/.test(heads[i].textContent)) anchor = heads[i];
    var box = el("div", { id: "drawpad" });
    anchor.parentNode.insertBefore(box, anchor);
    el("h1", { text: "Draw a digit" }, box);
    el("p", { text: "Let the network train for about a minute (watch the validation accuracy above), then draw a digit 0-9 " +
              "in the black box. The network's answer updates when you lift the pen." }, box);
    var row = el("div", { "class": "dp-row" }, box);
    var pad = el("canvas", { width: SIZE, height: SIZE, "class": "dp-pad", "aria-label": "Drawing area" }, row);
    var side = el("div", { "class": "dp-side" }, row);
    el("div", { "class": "dp-small", text: "What the network sees (28 x 28):" }, side);
    var seen = el("canvas", { width: 28, height: 28, "class": "dp-seen" }, side);
    var guess = el("div", { "class": "dp-guess", text: "Draw a digit" }, side);
    var bars = el("div", { "class": "dp-bars" }, side);
    var clear = el("button", { type: "button", "class": "dp-clear", text: "Clear" }, side);
    return { pad: pad, seen: seen, guess: guess, bars: bars, clear: clear };
  }

  function preprocess(pad, seen) {
    var d = pad.getContext("2d").getImageData(0, 0, SIZE, SIZE).data;
    var x0 = SIZE, y0 = SIZE, x1 = -1, y1 = -1;
    for (var y = 0; y < SIZE; y++) for (var x = 0; x < SIZE; x++) {
      if (d[(y * SIZE + x) * 4] > 20) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    }
    if (x1 < 0) return null;
    // area-average the bounding box down so its longer side is 20 px (a plain canvas resize skips pixels at this ratio)
    var w = x1 - x0 + 1, h = y1 - y0 + 1, s = 20 / Math.max(w, h);
    var ox = (28 - w * s) / 2, oy = (28 - h * s) / 2, img = new Float32Array(28 * 28);
    for (var yy = y0; yy <= y1; yy++) for (var xx = x0; xx <= x1; xx++) {
      var v = d[(yy * SIZE + xx) * 4] / 255;
      if (v === 0) continue;
      var tx = Math.floor(ox + (xx - x0 + 0.5) * s), ty = Math.floor(oy + (yy - y0 + 0.5) * s);
      img[ty * 28 + tx] += v * s * s;
    }
    // shift so the centre of mass sits at the image centre, and stretch so the brightest pixel is 1
    var m = 0, cx = 0, cy = 0, mx = 0;
    for (var r = 0; r < 28; r++) for (var c = 0; c < 28; c++) { var u = img[r * 28 + c]; m += u; cx += u * c; cy += u * r; if (u > mx) mx = u; }
    var dx = Math.round(13.5 - cx / m), dy = Math.round(13.5 - cy / m);
    var vol = new convnetjs.Vol(28, 28, 1, -0.5);
    var sg = seen.getContext("2d"), out = sg.createImageData(28, 28);
    for (var r2 = 0; r2 < 28; r2++) for (var c2 = 0; c2 < 28; c2++) {
      var sr = r2 - dy, sc = c2 - dx, val = 0;
      if (sr >= 0 && sr < 28 && sc >= 0 && sc < 28) val = Math.min(1, img[sr * 28 + sc] / mx);
      vol.set(c2, r2, 0, val - 0.5);
      var k = (r2 * 28 + c2) * 4;
      out.data[k] = out.data[k + 1] = out.data[k + 2] = Math.round(val * 255); out.data[k + 3] = 255;
    }
    sg.putImageData(out, 0, 0);
    return vol;
  }

  function predict(vol) {
    var out = net.forward(vol);
    var probs = new Array(10);
    for (var j = 0; j < 10; j++) probs[j] = out.w[j];
    return probs;
  }

  function show(ui, probs) {
    var best = 0;
    for (var j = 1; j < 10; j++) if (probs[j] > probs[best]) best = j;
    ui.guess.textContent = "Network says: " + best + "  (" + Math.round(probs[best] * 100) + "% sure)";
    ui.bars.innerHTML = "";
    for (var k = 0; k < 10; k++) {
      var line = el("div", { "class": "dp-bar" }, ui.bars);
      el("span", { "class": "dp-lab", text: String(k) }, line);
      var fill = el("span", { "class": "dp-fill" + (k === best ? " dp-best" : "") }, line);
      fill.style.width = Math.max(1, Math.round(probs[k] * 150)) + "px";
      el("span", { "class": "dp-pct", text: Math.round(probs[k] * 100) + "%" }, line);
    }
  }

  function start() {
    var ui = build(), g = ui.pad.getContext("2d"), drawing = false, last = null;
    function reset() {
      g.fillStyle = "#000"; g.fillRect(0, 0, SIZE, SIZE);
      ui.seen.getContext("2d").clearRect(0, 0, 28, 28);
      ui.guess.textContent = "Draw a digit"; ui.bars.innerHTML = "";
    }
    function pos(e) {
      var r = ui.pad.getBoundingClientRect(), t = e.touches ? e.touches[0] : e;
      return { x: (t.clientX - r.left) * SIZE / r.width, y: (t.clientY - r.top) * SIZE / r.height };
    }
    function down(e) { drawing = true; last = pos(e); move(e); e.preventDefault(); }
    function move(e) {
      if (!drawing) return;
      var p = pos(e);
      g.strokeStyle = "#fff"; g.lineWidth = PEN; g.lineCap = "round"; g.lineJoin = "round";
      g.beginPath(); g.moveTo(last.x, last.y); g.lineTo(p.x + 0.01, p.y); g.stroke();
      last = p; e.preventDefault();
    }
    function up() {
      if (!drawing) return;
      drawing = false;
      var vol = preprocess(ui.pad, ui.seen);
      if (vol) show(ui, predict(vol));
    }
    ui.pad.addEventListener("mousedown", down); ui.pad.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
    ui.pad.addEventListener("touchstart", down, { passive: false });
    ui.pad.addEventListener("touchmove", move, { passive: false });
    ui.pad.addEventListener("touchend", up);
    ui.clear.addEventListener("click", reset);
    reset();
  }

  window.studioDrawpad = { preprocess: preprocess, predict: predict, SIZE: SIZE };  // for testing from the console

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
