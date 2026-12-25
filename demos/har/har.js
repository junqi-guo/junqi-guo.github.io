/* Phone activity recognition page (Hands-on AI & STEM Teaching Studio, MIT). Needs har-core.js. */
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var BASE = "/lab01-assets-2/har/model/";
  var COLORS = ["#d64545", "#2f9e44", "#1d4ed8"];
  var ACT_COLORS = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#ca8a04", "#64748b", "#db2777", "#0d9488", "#b91c1c", "#4d7c0f"];
  function actColor(k) { return ACT_COLORS[k % ACT_COLORS.length]; }
  var G = 9.80665, RATE = 50, WIN = 128, HOP = 64;
  var info, net, replay, replayInfo;
  var liveInfo, liveNet; // the network for live recognition and recording: the studio's, or one the student loads (milestone 5)

  function fmt(p) { return (100 * p).toFixed(0) + "%"; }
  function argmax(a) { var k = 0; for (var i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; }

  function drawBars(el, p, classes) {
    var k = argmax(p);
    el.innerHTML = classes.map(function (c, i) {
      return '<div class="bar' + (i === k ? " top" : "") + '"><span>' + c + '</span><div class="tr"><span style="width:' + (100 * p[i]).toFixed(1) +
        '%"></span></div><span class="v">' + fmt(p[i]) + "</span></div>";
    }).join("");
  }

  // signals: array of [ax, ay, az, gx, gy, gz] readings (oldest first); shows the last 10 s
  function drawSignals(cv, rows) {
    var ctx = cv.getContext("2d"), W = cv.width, H = cv.height, n = RATE * 10;
    ctx.clearRect(0, 0, W, H);
    var start = Math.max(0, rows.length - n), half = H / 2;
    [[0, 2.5, "acceleration (g)"], [3, 4, "rotation (rad/s)"]].forEach(function (cfg, panel) {
      var top = panel * half, mid = top + half / 2, sc = (half / 2 - 6) / cfg[1];
      ctx.strokeStyle = "#e4e7eb"; ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(W, mid); ctx.stroke();
      ctx.fillStyle = "#7b8794"; ctx.font = "11px system-ui"; ctx.fillText(cfg[2] + "  ±" + cfg[1], 4, top + 12);
      for (var a = 0; a < 3; a++) {
        ctx.strokeStyle = COLORS[a]; ctx.lineWidth = 1.2; ctx.beginPath();
        for (var i = start; i < rows.length; i++) {
          var x = (i - (rows.length - n)) / n * W, v = Math.max(-cfg[1], Math.min(cfg[1], rows[i][cfg[0] + a]));
          var y = mid - v * sc;
          if (i === start) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    });
    ctx.strokeStyle = "#cbd2d9"; ctx.beginPath(); ctx.moveTo(0, half); ctx.lineTo(W, half); ctx.stroke();
  }

  // last WIN readings -> 6 rows of Float32Array
  function windowOf(rows, end) {
    var w = []; for (var c = 0; c < 6; c++) w.push(new Float32Array(WIN));
    for (var i = 0; i < WIN; i++) { var r = rows[end - WIN + i]; for (var c2 = 0; c2 < 6; c2++) w[c2][i] = r[c2]; }
    return w;
  }

  function turnAboutX(deg) {
    var a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
    return [[1, 0, 0], [0, c, -s], [0, s, c]];
  }

  // ---------------- replay ----------------
  var rp = { rec: 0, pos: 0, playing: false, rows: [], preds: [], correct: 0, total: 0, timer: null, last: 0 };
  function trueAt(rec, i) {
    var segs = replayInfo.recordings[rec].segments;
    for (var k = 0; k < segs.length; k++) if (i >= segs[k][0] && i < segs[k][0] + segs[k][1]) return segs[k][2];
    return -1;
  }
  function replayReading(rec, i, R) {
    var r = replayInfo.recordings[rec], o = (r.start + i) * 6, sc = replayInfo.scale, v = [];
    for (var c = 0; c < 6; c++) v.push(replay[o + c] * sc[c]);
    var a = HarCore.apply(R, v.slice(0, 3)), g = HarCore.apply(R, v.slice(3));
    return a.concat(g);
  }
  function resetReplay() {
    rp.pos = 0; rp.rows = []; rp.preds = []; rp.correct = 0; rp.total = 0;
    $("rbig").textContent = ""; $("rbars").innerHTML = ""; $("rscore").textContent = "Press Play.";
    drawSignals($("rsig"), []); drawTimeline();
  }
  function drawTimeline() {
    var cv = $("rtime"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height, r = replayInfo.recordings[rp.rec], n = r.length;
    ctx.clearRect(0, 0, W, H);
    ctx.font = "11px system-ui"; ctx.fillStyle = "#52606d";
    ctx.fillText("true", 2, 20); ctx.fillText("network", 2, 52);
    var x0 = 56, w = W - x0 - 4;
    r.segments.forEach(function (s) { ctx.fillStyle = ACT_COLORS[s[2]]; ctx.fillRect(x0 + s[0] / n * w, 8, Math.max(1, s[1] / n * w), 18); });
    rp.preds.forEach(function (p) {
      ctx.fillStyle = ACT_COLORS[p.k]; ctx.globalAlpha = p.ok ? 1 : 0.9;
      ctx.fillRect(x0 + (p.end - HOP) / n * w, 40, Math.max(1, HOP / n * w), 18);
      if (!p.ok) { ctx.fillStyle = "#111"; ctx.fillRect(x0 + (p.end - HOP) / n * w, 60, Math.max(1, HOP / n * w), 3); }
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#111"; ctx.fillRect(x0 + rp.pos / n * w, 4, 1.5, 60);
  }
  function stepReplay(nReadings) {
    var r = replayInfo.recordings[rp.rec], R = turnAboutX(+$("turn").value), changed = false;
    for (var s = 0; s < nReadings && rp.pos < r.length; s++) {
      rp.rows.push(replayReading(rp.rec, rp.pos, R)); rp.pos++;
      if (rp.rows.length > RATE * 12) rp.rows.shift();
      if (rp.pos >= WIN && (rp.pos - WIN) % HOP === 0) {
        var p = net.probs(windowOf(rp.rows, rp.rows.length)), k = argmax(p);
        var t = trueAt(rp.rec, rp.pos - WIN); // the label UCI gave this window (it covers readings pos-128 ... pos-1)
        var ok = k === t; rp.total++; if (ok) rp.correct++;
        rp.preds.push({ end: rp.pos, k: k, ok: ok });
        $("rbig").textContent = info.classes[k];
        drawBars($("rbars"), p, info.classes);
        $("rscore").innerHTML = "Truth now: <b>" + (t >= 0 ? info.classes[t] : "?") + "</b> · windows so far " + rp.total + ", right " + rp.correct +
          " (" + (100 * rp.correct / rp.total).toFixed(1) + "%)";
        changed = true;
      }
    }
    drawSignals($("rsig"), rp.rows);
    if (changed || rp.pos % 25 === 0) drawTimeline();
    if (rp.pos >= r.length) { pauseReplay(); $("rscore").innerHTML += " · end of recording"; }
  }
  function playReplay() {
    if (rp.pos >= replayInfo.recordings[rp.rec].length) resetReplay();
    rp.playing = true; $("play").textContent = "Pause"; rp.last = performance.now();
    (function tick(now) {
      if (!rp.playing) return;
      var n = Math.floor((now - rp.last) / 1000 * RATE * +$("speed").value);
      if (n > 0) { rp.last += n / (RATE * +$("speed").value) * 1000; stepReplay(Math.min(n, 400)); }
      requestAnimationFrame(tick);
    })(rp.last);
  }
  function pauseReplay() { rp.playing = false; $("play").textContent = "Play"; }

  // ---------------- live sensors ----------------
  var lv = { on: false, flip: 1, R: null, raw: [], rows: [], since: 0, nextT: null, events: [], last: -1, hist: [], times: [], rec: null, recs: [], wake: null };
  function onMotion(e) {
    var a = e.accelerationIncludingGravity, r = e.rotationRate;
    if (!a || a.x === null) return;
    var t = e.timeStamp;
    var acc = [lv.flip * a.x / G, lv.flip * a.y / G, lv.flip * a.z / G];
    // rotationRate: alpha about z, beta about x, gamma about y, in degrees per second
    var gyr = r && r.alpha !== null ? [r.beta * Math.PI / 180, r.gamma * Math.PI / 180, r.alpha * Math.PI / 180] : [0, 0, 0];
    lv.events.push([t].concat(acc, gyr)); lv.times.push(t);
    if (lv.times.length > 200) lv.times.shift();
    resample();
  }
  // linear interpolation onto a 50 Hz grid (20 ms), whatever rate the phone delivers
  function resample() {
    var ev = lv.events;
    if (ev.length < 2) return;
    if (lv.nextT === null) lv.nextT = ev[0][0];
    var j = 0;
    while (true) {
      while (j < ev.length - 1 && ev[j + 1][0] < lv.nextT) j++;
      if (j >= ev.length - 1) break;
      var e0 = ev[j], e1 = ev[j + 1], f = (lv.nextT - e0[0]) / Math.max(1e-6, e1[0] - e0[0]), v = [];
      for (var c = 1; c <= 6; c++) v.push(e0[c] + f * (e1[c] - e0[c]));
      lv.nextT += 1000 / RATE;
      pushReading(v);
    }
    lv.events = ev.slice(Math.max(0, j));
  }
  function pushReading(v) {
    lv.raw.push(v); if (lv.raw.length > RATE * 12) lv.raw.shift();
    if (!lv.R) return;
    var row = HarCore.apply(lv.R, v.slice(0, 3)).concat(HarCore.apply(lv.R, v.slice(3)));
    lv.rows.push(row); if (lv.rows.length > RATE * 12) lv.rows.shift();
    lv.since++;
    if (lv.rec && lv.rec.started) lv.rec.rows.push(row);
    if (lv.rows.length >= WIN && lv.since >= HOP) {
      lv.since = 0;
      var p = liveNet.probs(windowOf(lv.rows, lv.rows.length)), k = argmax(p);
      $("lbig").textContent = liveInfo.classes[k]; drawBars($("lbars"), p, liveInfo.classes);
      lv.hist.push(k); if (lv.hist.length > 94) lv.hist.shift(); drawHist();
      if (lv.rec && lv.rec.started) lv.rec.preds.push(k);
      if (k !== lv.last && $("speak").checked) say(liveInfo.classes[k]);
      lv.last = k;
    }
  }
  var lastDraw = 0;
  function liveLoop(now) {
    if (!lv.on) return;
    if (now - lastDraw > 100) {
      lastDraw = now;
      drawSignals($("lsig"), lv.R ? lv.rows : lv.raw);
      if (lv.times.length > 20) {
        var hz = (lv.times.length - 1) / ((lv.times[lv.times.length - 1] - lv.times[0]) / 1000);
        $("rate").textContent = "sensor events: " + hz.toFixed(0) + " per second (the page resamples to 50)";
      }
    }
    requestAnimationFrame(liveLoop);
  }
  function drawHist() {
    var cv = $("lhist"), ctx = cv.getContext("2d"), W = cv.width, n = 94, w = W / n;
    ctx.clearRect(0, 0, W, cv.height);
    lv.hist.forEach(function (k, i) { ctx.fillStyle = actColor(k); ctx.fillRect((n - lv.hist.length + i) * w, 6, w - 1, 28); });
  }
  function say(text) {
    try { if (window.speechSynthesis) { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(text)); } } catch (e) { /* no speech */ }
  }
  function mean(rows, from, n) {
    var m = [0, 0, 0, 0, 0, 0], k = 0;
    for (var i = Math.max(0, rows.length - n); i < rows.length; i++) { for (var c = 0; c < 6; c++) m[c] += rows[i][c]; k++; }
    return m.map(function (v) { return v / Math.max(1, k); });
  }
  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  function startSensors() {
    var go = function () {
      window.addEventListener("devicemotion", onMotion);
      lv.on = true; requestAnimationFrame(liveLoop);
      $("start").disabled = true; $("check").disabled = false; $("calib").disabled = false;
      if (navigator.wakeLock) navigator.wakeLock.request("screen").then(function (w) { lv.wake = w; }).catch(function () {});
      say(""); // unlocks speech on phones that need a tap first
      setTimeout(function () {
        if (lv.times.length < 5) $("rate").textContent = "No motion data arrived. This needs a phone with motion sensors and a secure (https) page.";
      }, 2500);
    };
    if (typeof DeviceMotionEvent !== "undefined" && typeof DeviceMotionEvent.requestPermission === "function") {
      DeviceMotionEvent.requestPermission().then(function (s) {
        if (s === "granted") go(); else $("rate").textContent = "Motion sensors were not allowed. Reload the page and allow them.";
      }).catch(function (e) { $("rate").textContent = "Could not ask for the motion sensors: " + e.message; });
    } else if (typeof DeviceMotionEvent === "undefined") {
      $("rate").textContent = "This browser has no motion sensors. Open the page on a phone.";
    } else go();
  }
  function checkSigns() {
    $("checkr").textContent = "measuring…";
    wait(1200).then(function () {
      var m = mean(lv.raw, 0, RATE), z = m[2] * lv.flip;
      if (Math.abs(Math.abs(z) - 1) > 0.25) { $("checkr").textContent = "z = " + z.toFixed(2) + " g: is the phone flat and still? Try again."; return; }
      lv.flip = z > 0 ? 1 : -1;
      lv.raw = []; lv.events = []; lv.nextT = null;
      $("checkr").textContent = "z = " + z.toFixed(2) + " g → " + (lv.flip > 0 ? "standard signs." : "this phone reports −1 g; the page flips the signs.");
      $("step1").classList.add("done");
    });
  }
  function calibrate() {
    $("calib").disabled = true;
    var n = 5;
    (function count() {
      $("calibr").textContent = "put the phone in place: " + n + "…";
      if (n-- > 0) { setTimeout(count, 1000); return; }
      $("calibr").textContent = "stand still… measuring 3 s";
      say("Stand still");
      wait(3000).then(function () {
        var m = mean(lv.raw, 0, RATE * 3), g = m.slice(0, 3), mag = Math.hypot(g[0], g[1], g[2]);
        // movement check: spread of the acceleration over the 3 s
        var sd = 0, k = 0;
        for (var i = Math.max(0, lv.raw.length - RATE * 3); i < lv.raw.length; i++) { sd += Math.pow(Math.hypot(lv.raw[i][0], lv.raw[i][1], lv.raw[i][2]) - mag, 2); k++; }
        sd = Math.sqrt(sd / Math.max(1, k));
        $("calib").disabled = false;
        if (mag < 0.7 || mag > 1.3 || sd > 0.08) { $("calibr").textContent = "That was not still enough (|g| = " + mag.toFixed(2) + ", wobble " + sd.toFixed(2) + "). Try again."; say("Try again"); return; }
        lv.R = HarCore.rotationOnto(g, liveInfo.standing_gravity || info.standing_gravity || [1, 0, 0]); lv.rows = []; lv.since = 0; lv.hist = []; lv.last = -1;
        $("calibr").textContent = "done. Up for this phone was (" + g.map(function (v) { return v.toFixed(2); }).join(", ") + ") g. Recognition is on.";
        $("step2").classList.add("done"); $("rec").disabled = false; $("recs").textContent = "Ready to record.";
        say("Ready");
      });
    })();
  }

  // ---------------- recording ----------------
  function recLabel() { var v = $("act").value; return v === "new" ? ($("actnew").value.trim() || "new activity") : v; }
  function record() {
    var label = recLabel(), secs = +$("dur").value, n = 5;
    $("rec").disabled = true;
    lv.rec = { label: label, rows: [], preds: [], classes: liveInfo.classes, started: false };
    (function count() {
      $("recs").textContent = "Recording \"" + label + "\" starts in " + n + " s…";
      if (n-- > 0) { setTimeout(count, 1000); return; }
      say("Start " + label); lv.rec.started = true;
      var t0 = Date.now();
      (function tick() {
        var left = secs - (Date.now() - t0) / 1000;
        if (left > 0) { $("recs").textContent = "Recording \"" + label + "\": " + Math.ceil(left) + " s left (" + lv.rec.rows.length + " readings)"; setTimeout(tick, 250); return; }
        var r = lv.rec; lv.rec = null; r.started = false; say("Stop");
        lv.recs.push(r); showRecs(); $("rec").disabled = false;
        $("recs").textContent = "Saved \"" + label + "\": " + r.rows.length + " readings (" + (r.rows.length / RATE).toFixed(1) + " s).";
      })();
    })();
  }
  function showRecs() {
    var tb = $("rectab").querySelector("tbody");
    tb.innerHTML = lv.recs.map(function (r, i) {
      var cnt = {}; r.preds.forEach(function (k) { cnt[k] = (cnt[k] || 0) + 1; });
      var said = Object.keys(cnt).sort(function (a, b) { return cnt[b] - cnt[a]; }).map(function (k) { return r.classes[k] + " " + Math.round(100 * cnt[k] / r.preds.length) + "%"; }).join(", ");
      return "<tr><td>" + (i + 1) + "</td><td>" + r.label + "</td><td>" + (r.rows.length / RATE).toFixed(1) + "</td><td>" + (said || "–") + "</td></tr>";
    }).join("");
    $("rectab").style.display = lv.recs.length ? "" : "none";
    $("dl").disabled = $("clearrec").disabled = !lv.recs.length;
  }
  function download() {
    var lines = ["recording,label,time_s,acc_x_g,acc_y_g,acc_z_g,gyro_x_rad_s,gyro_y_rad_s,gyro_z_rad_s"];
    lv.recs.forEach(function (r, i) {
      r.rows.forEach(function (row, j) {
        lines.push([i + 1, '"' + r.label.replace(/"/g, "'") + '"', (j / RATE).toFixed(2)].concat(row.map(function (v) { return v.toFixed(5); })).join(","));
      });
    });
    var blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv" }), a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = "my-activity-recordings.csv"; document.body.appendChild(a); a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }

  // ---------------- your own model (project milestone 5) ----------------
  function setActivities() {
    $("act").innerHTML = liveInfo.classes.map(function (c) { return "<option>" + c + "</option>"; }).join("") + '<option value="new">a new activity…</option>';
    $("actnew").style.display = "none";
  }
  function useModel(i, n, own) {
    liveInfo = i; liveNet = n; lv.hist = []; lv.last = -1; drawHist(); $("lbig").textContent = ""; $("lbars").innerHTML = "";
    setActivities(); $("ownreset").style.display = own ? "" : "none";
  }
  // checks a student's export (har-model.json + har-weights.bin from the milestone-5 notebook); returns an error text or ""
  function checkOwn(i, w) {
    if (!i || !Array.isArray(i.layers) || !Array.isArray(i.classes)) return "har-model.json has no layers or classes.";
    var names = i.layers.map(function (l) { return l.name; }).join(",");
    if (names !== "c1,c2,c3,fc") return "the layers must be c1, c2, c3, fc (a HarCNN), not " + names + ".";
    if (i.layers[0].kernel[1] !== 6) return "the network must have 6 input channels (the phone's acceleration and rotation rate).";
    for (var j = 0; j < 3; j++) if (i.layers[j].kernel[0] % 2 !== 1) return "kernel widths must be odd.";
    if (i.layers[3].kernel[1] !== i.classes.length) return "the network has " + i.layers[3].kernel[1] + " outputs but " + i.classes.length + " class names.";
    if (!i.mean || i.mean.length !== 6 || !i.spread || i.spread.length !== 6) return "mean and spread must have 6 values each.";
    if (w.byteLength % 4) return "har-weights.bin is not a file of 32-bit numbers.";
    return "";
  }
  function loadOwn(files) {
    var js = null, bin = null;
    Array.prototype.forEach.call(files, function (f) { if (/\.json$/i.test(f.name)) js = f; else if (/\.bin$/i.test(f.name)) bin = f; });
    if (!js || !bin) { $("ownr").textContent = "Choose both files together: har-model.json and har-weights.bin."; return; }
    Promise.all([js.text(), bin.arrayBuffer()]).then(function (res) {
      var i = JSON.parse(res[0]), err = checkOwn(i, res[1]);
      if (err) throw new Error(err);
      var n = HarCore.makeNet(new Float32Array(res[1]), i);   // throws if the number of weights does not match the layers
      var rows = []; for (var t = 0; t < WIN; t++) rows.push(replayReading(0, t, turnAboutX(0)));
      var p = n.probs(windowOf(rows, WIN));                         // one replay window as a smoke test
      if (p.some(function (v) { return !isFinite(v); })) throw new Error("the network gives invalid numbers.");
      useModel(i, n, true);
      $("ownr").textContent = "Using your model: " + i.classes.length + " activities (" + i.classes.join(", ") + "), " +
        (i.params ? i.params.toLocaleString("en-US") + " parameters" : "parameters unknown") + (i.note ? " · " + i.note : "") +
        ". The replay above still uses the studio's model. Calibrate again (step 2) if your model was trained differently.";
    }).catch(function (e) { $("ownr").textContent = "Could not use these files: " + e.message; });
  }

  // ---------------- start ----------------
  Promise.all([
    fetch(BASE + "har-model.json").then(function (r) { return r.json(); }),
    fetch(BASE + "har-weights.bin").then(function (r) { return r.arrayBuffer(); }),
    fetch(BASE + "har-replay.json").then(function (r) { return r.json(); }),
    fetch(BASE + "har-replay.bin").then(function (r) { return r.arrayBuffer(); })
  ]).then(function (res) {
    info = res[0]; net = HarCore.makeNet(new Float32Array(res[1]), info);
    liveInfo = info; liveNet = net;
    replayInfo = res[2]; replay = new Int16Array(res[3]);
    var cm = info.confusion, sit = cm[3][4], stand = cm[4][3];
    $("model").innerHTML = "A 1D convolutional network with " + info.params.toLocaleString("en-US") + " parameters, trained by the studio in PyTorch on the 21 training " +
      "people of UCI HAR (" + info.train_seconds + " s on one GPU). On the 9 test people it is right " + (100 * info.test_accuracy).toFixed(1) +
      "% of the time, and " + (100 * info.test_accuracy_turned).toFixed(1) + "% when their recordings are turned to random directions. Its most common mistakes: " +
      sit + " sitting windows taken for standing and " + stand + " the other way round.";
    $("person").innerHTML = replayInfo.recordings.map(function (r, i) { return '<option value="' + i + '">test person ' + r.person + " (" + Math.round(r.length / RATE / 60) + " min)</option>"; }).join("");
    $("rlegend").innerHTML = info.classes.map(function (c, i) { return '<span><i style="background:' + ACT_COLORS[i] + '"></i>' + c + "</span>"; }).join("") +
      "<span>· black tick under the network row: a wrong window</span>";
    setActivities();
    resetReplay();
  }).catch(function (e) { $("model").textContent = "Could not load the network: " + e.message; });

  $("play").onclick = function () { if (rp.playing) pauseReplay(); else playReplay(); };
  $("restart").onclick = function () { pauseReplay(); resetReplay(); };
  $("person").onchange = function () { rp.rec = +this.value; pauseReplay(); resetReplay(); };
  $("turn").oninput = function () { $("turnv").textContent = this.value + "°"; };
  $("start").onclick = startSensors;
  $("check").onclick = checkSigns;
  $("calib").onclick = calibrate;
  $("rec").onclick = record;
  $("act").onchange = function () { $("actnew").style.display = this.value === "new" ? "" : "none"; };
  $("dl").onclick = download;
  $("ownmodel").onchange = function () { if (this.files.length) loadOwn(this.files); };
  $("ownreset").onclick = function () { useModel(info, net, false); $("ownmodel").value = ""; $("ownr").textContent = "Back to the studio's model."; };
  $("clearrec").onclick = function () { if (confirm("Delete all recordings on this page?")) { lv.recs = []; showRecs(); } };
  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "visible" && lv.on && navigator.wakeLock) navigator.wakeLock.request("screen").then(function (w) { lv.wake = w; }).catch(function () {});
  });
})();
