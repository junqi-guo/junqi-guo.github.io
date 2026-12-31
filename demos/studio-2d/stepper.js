/* Shared step-by-step walkthrough engine for the studio's explainer demos.
 * Self-written for the Hands-on AI Teaching Studio. Licence: MIT.
 * A demo supplies a list of steps; each step has a phase key, a title, a text (HTML),
 * optional formulas (KaTeX source, numbers already filled in) and optional extra HTML.
 * The engine draws the controls (Back / Next step / Play all / Start over), the phase chips
 * and the explanation card, reads and writes #step=N in the URL hash, and calls
 * onStep(index, step) so the demo can redraw its picture. Needs katex.min.js loaded first.
 */
(function () {
  "use strict";

  function tex(t, cls) {
    var d = document.createElement("div"); d.className = cls || "st-tex"; d.setAttribute("data-tex", t);
    try { katex.render(t, d, { displayMode: true, throwOnError: false }); } catch (err) { d.textContent = t; }
    return d;
  }
  // split a formula at its top-level "=" signs (outside braces) into aligned lines
  function splitEq(t) {
    var parts = [], depth = 0, last = 0;
    for (var i = 0; i < t.length; i++) {
      var ch = t[i];
      if (ch === "{") depth++; else if (ch === "}") depth--;
      else if (ch === "=" && depth === 0 && t[i - 1] !== "\\" && t[i - 1] !== "&") { parts.push(t.slice(last, i)); last = i + 1; }
    }
    parts.push(t.slice(last));
    if (parts.length < 3 && !(parts.length === 2 && parts[0].trim() === "")) return null;
    var lines = [];
    if (parts[0].trim() === "") { parts.shift(); lines.push("&= " + parts.shift()); }
    else { lines.push(parts.shift() + " &= " + parts.shift()); }
    parts.forEach(function (q) { lines.push("&= " + q); });
    return "\\begin{aligned}" + lines.join(" \\\\ ") + "\\end{aligned}";
  }
  // re-typeset formulas that overflow their box as aligned lines
  function fitTex(box) {
    Array.prototype.forEach.call(box.querySelectorAll(".st-tex"), function (d) {
      if (d.scrollWidth <= d.clientWidth + 1) return;
      var t2 = splitEq(d.getAttribute("data-tex"));
      if (t2) { try { katex.render(t2, d, { displayMode: true, throwOnError: false }); } catch (err) { /* keep */ } }
      if (d.scrollWidth > d.clientWidth + 1) d.style.fontSize = Math.max(0.72, d.clientWidth / d.scrollWidth * 0.98).toFixed(2) + "em";   // still too wide: smaller type
    });
  }
  // render $...$ inside a plain string
  function inline(s) {
    return String(s).replace(/\$([^$]+)\$/g, function (m, t) {
      try { return katex.renderToString(t, { throwOnError: false }); } catch (err) { return t; }
    });
  }
  function readHash() {
    var h = {}, s = (location.hash || "").replace(/^#/, "");
    s.split("&").forEach(function (kv) { if (!kv) return; var i = kv.indexOf("="); h[decodeURIComponent(i < 0 ? kv : kv.slice(0, i))] = i < 0 ? "" : decodeURIComponent(kv.slice(i + 1)); });
    return h;
  }

  /* opts: { bar: element, card: element, phases: [{key, label}], getSteps: fn -> steps,
   *         onStep: fn(i, step), playMs: 2600, cardLabel: "..." } */
  function Stepper(opts) {
    var steps = opts.getSteps(), i = 0, timer = null;
    var bar = opts.bar, card = opts.card;
    bar.classList.add("st-bar");
    bar.innerHTML =
      '<button type="button" class="st-prev">&#9664; Back</button>' +
      '<button type="button" class="st-next">Next step &#9654;</button>' +
      '<button type="button" class="st-play">Play all</button>' +
      '<button type="button" class="st-reset">Start over</button>' +
      '<span class="st-count"></span>' +
      '<div class="st-phases"></div>';
    var bPrev = bar.querySelector(".st-prev"), bNext = bar.querySelector(".st-next"), bPlay = bar.querySelector(".st-play"),
      bReset = bar.querySelector(".st-reset"), cnt = bar.querySelector(".st-count"), ph = bar.querySelector(".st-phases");
    (opts.phases || []).forEach(function (p, k) {
      var b = document.createElement("button"); b.type = "button"; b.className = "st-ph st-ph" + (k % 5); b.textContent = p.label; b.setAttribute("data-k", p.key);
      b.addEventListener("click", function () { stop(); for (var j = 0; j < steps.length; j++) if (steps[j].phase === p.key) { go(j); break; } });
      ph.appendChild(b);
    });

    function drawCard() {
      var S = steps[i];
      card.classList.add("st-card");
      card.innerHTML = '<div class="st-stepno">Step ' + (i + 1) + " of " + steps.length + '</div><div class="st-title">' + inline(S.title) + '</div><div class="st-text">' + inline(S.text || "") + "</div>";
      if (S.tex && S.tex.length) {
        var lb = document.createElement("div"); lb.className = "st-lbl"; lb.textContent = S.texLabel || opts.cardLabel || "Formula, with the numbers filled in"; card.appendChild(lb);
        S.tex.forEach(function (t) { card.appendChild(tex(t)); });
      }
      var sy = window.StepperSymbols && window.StepperSymbols[String(S.title).replace(/<[^>]+>/g, "")];
      if (sy) { var sd = document.createElement("div"); sd.className = "st-text st-sym"; sd.innerHTML = "<b>Symbols:</b> " + inline(sy); card.appendChild(sd); }
      if (S.html) { var hd = document.createElement("div"); hd.className = "st-html"; hd.innerHTML = inline(S.html); card.appendChild(hd); }
      if (S.after) { var af = document.createElement("div"); af.className = "st-text st-after"; af.innerHTML = inline(S.after); card.appendChild(af); }
      fitTex(card);
    }
    function drawBar() {
      bPrev.disabled = i === 0; bNext.disabled = i === steps.length - 1;
      cnt.textContent = (i + 1) + " / " + steps.length;
      Array.prototype.forEach.call(ph.children, function (b) { b.classList.toggle("on", b.getAttribute("data-k") === steps[i].phase); });
      bPlay.textContent = timer ? "Pause" : "Play all";
    }
    function go(j, noHash) {
      i = Math.max(0, Math.min(steps.length - 1, j));
      drawCard(); drawBar();
      if (opts.onStep) opts.onStep(i, steps[i]);
      if (!noHash && opts.hash !== false) {
        var h = readHash(); h.step = String(i + 1);
        var s = Object.keys(h).map(function (k) { return encodeURIComponent(k) + (h[k] === "" ? "" : "=" + encodeURIComponent(h[k])); }).join("&");
        if (history.replaceState) history.replaceState(null, "", "#" + s);
      }
    }
    function stop() { if (timer) { clearInterval(timer); timer = null; } drawBar(); }
    function play() {
      if (timer) { stop(); return; }
      if (i === steps.length - 1) go(0);
      timer = setInterval(function () { if (i >= steps.length - 1) { stop(); return; } go(i + 1); }, opts.playMs || 2600);
      drawBar();
    }
    bPrev.addEventListener("click", function () { stop(); go(i - 1); });
    bNext.addEventListener("click", function () { stop(); go(i + 1); });
    bPlay.addEventListener("click", play);
    bReset.addEventListener("click", function () { stop(); go(0); });
    window.addEventListener("hashchange", function () { var h = readHash(); if (h.step) { stop(); go((parseInt(h.step, 10) || 1) - 1, true); } });

    var h0 = readHash(); if (h0.step) i = (parseInt(h0.step, 10) || 1) - 1;
    go(i, true);
    return {
      go: function (j) { stop(); go(j); }, index: function () { return i; }, step: function () { return steps[i]; }, count: function () { return steps.length; },
      // rebuild the step list (e.g. after the data changed) and keep the current position
      refresh: function () { steps = opts.getSteps(); go(Math.min(i, steps.length - 1), true); },
      stop: stop,
    };
  }

  // how many decimals the numbers in a formula need so that the printed numbers give the printed result:
  // start with k decimals and add up to four; calc gets the rounded numbers, the result is printed with kr decimals
  function digits(vals, k, kr, calc) {
    var want = calc(vals).toFixed(kr);
    for (var q = k; q < k + 4; q++) if (calc(vals.map(function (v) { return +v.toFixed(q); })).toFixed(kr) === want) return q;
    return k + 4;
  }

  window.Stepper = Stepper;
  window.StepperUtil = { tex: tex, fitTex: fitTex, inline: inline, readHash: readHash, digits: digits };
})();
