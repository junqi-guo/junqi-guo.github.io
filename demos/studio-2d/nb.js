/* Naive Bayes spam filter: type a message, see P(spam) and what each word contributes.
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT.
 * The model (nb-model.json) was trained in Python by make_nb_model.py with scikit-learn's CountVectorizer and
 * MultinomialNB; this file reproduces scikit-learn's tokenizer (lower-case, runs of 5+ digits -> "longnumber",
 * then every run of 2 or more word characters) and its prediction:
 *   log-odds = log P(spam)/P(ham) + sum over words of count(word) * [log P(word|spam) - log P(word|ham)],
 *   P(spam | message) = 1 / (1 + exp(-log-odds)). Words not in the vocabulary are ignored, as in scikit-learn.
 */
(function (root) {
  "use strict";
  function tokenize(text) {
    var s = text.toLowerCase().replace(/\p{Nd}{5,}/gu, " longnumber ");
    return (s.match(/[\p{L}\p{N}_]{2,}/gu) || []).filter(function (t) { return Array.from(t).length >= 2; });
  }
  function Model(m) {
    this.m = m; this.index = new Map();
    for (var i = 0; i < m.words.length; i++) this.index.set(m.words[i], i);
  }
  Model.prototype.explain = function (text) {
    var toks = tokenize(text), counts = new Map(), unknown = [];
    toks.forEach(function (t) { counts.set(t, (counts.get(t) || 0) + 1); });
    var z = this.m.prior_log_odds, rows = [], self = this;
    counts.forEach(function (c, w) {
      var i = self.index.get(w);
      if (i === undefined) { unknown.push(w); return; }
      var d = self.m.delta[i] * c; z += d;
      rows.push({ word: w, count: c, contrib: d, spam: self.m.count_spam[i], ham: self.m.count_ham[i] });
    });
    return { tokens: toks, rows: rows, unknown: unknown, logOdds: z, p: 1 / (1 + Math.exp(-z)) };
  };
  // Training = counting. Adding labelled messages and recomputing every word's log-ratio gives exactly the model that
  // MultinomialNB(alpha=1).fit would give on the original training messages plus the added ones (new words join the vocabulary).
  Model.prototype.teach = function (text, label) {  // label 1 = spam, 0 = normal
    var m = this.m, self = this, toks = tokenize(text);
    if (!m.tot) { m.tot = [0, 0]; for (var k = 0; k < m.words.length; k++) { m.tot[0] += m.count_ham[k]; m.tot[1] += m.count_spam[k]; } }
    toks.forEach(function (t) {
      var i = self.index.get(t);
      if (i === undefined) { i = m.words.length; m.words.push(t); m.count_ham.push(0); m.count_spam.push(0); m.delta.push(0); self.index.set(t, i); }
      if (label) m.count_spam[i]++; else m.count_ham[i]++;
      m.tot[label ? 1 : 0]++;
    });
    m.n_train[label ? 1 : 0]++;
    var V = m.words.length, ls = Math.log(m.tot[1] + V), lh = Math.log(m.tot[0] + V);
    for (var j = 0; j < V; j++) m.delta[j] = (Math.log(m.count_spam[j] + 1) - ls) - (Math.log(m.count_ham[j] + 1) - lh);
    m.prior_log_odds = Math.log(m.n_train[1] / m.n_train[0]);
    return toks.length;
  };
  var API = { tokenize: tokenize, Model: Model };
  if (typeof module !== "undefined" && module.exports) { module.exports = API; return; }
  root.NBSpam = API;

  function esc(s) { return s.replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function readHash() {
    var out = {}; (location.hash || "").replace(/^#/, "").split("&").forEach(function (kv) { if (!kv) return; var i = kv.indexOf("="); out[decodeURIComponent(kv.slice(0, i < 0 ? kv.length : i))] = i < 0 ? "" : decodeURIComponent(kv.slice(i + 1).replace(/\+/g, " ")); });
    return out;
  }

  root.NBDemo = function (examples) {
    var box = document.getElementById("msg"), out = document.getElementById("result"), exRow = document.getElementById("examples");
    var model = null;
    examples.forEach(function (e) {
      var b = document.createElement("button"); b.type = "button"; b.textContent = e[0];
      b.addEventListener("click", function () { box.value = e[1]; render(); }); exRow.appendChild(b);
    });
    var clr = document.createElement("button"); clr.type = "button"; clr.textContent = "Clear";
    clr.addEventListener("click", function () { box.value = ""; render(); box.focus(); }); exRow.appendChild(clr);
    var h = readHash(); if (h.text != null) box.value = h.text;
    var teachBox = document.getElementById("teach"), teachMsg = document.getElementById("teach-msg"), raw = null, taught = [0, 0];
    function teach(label) {
      if (!model) return;
      if (!box.value.trim()) { teachMsg.textContent = "Type a message first, then tell the filter what it is."; return; }
      var n = model.teach(box.value, label); taught[label]++;
      teachMsg.textContent = "Retrained on " + (model.m.n_train[0] + model.m.n_train[1]) + " messages, including " + (taught[0] + taught[1]) +
        " of yours (" + taught[1] + " spam, " + taught[0] + " normal). This message added " + n + " words to the " + (label ? "spam" : "normal") + " counts.";
      render();
    }
    if (teachBox) {
      [["This is spam", 1], ["This is normal", 0]].forEach(function (x) {
        var b = document.createElement("button"); b.type = "button"; b.textContent = x[0]; b.addEventListener("click", function () { teach(x[1]); }); teachBox.appendChild(b);
      });
      var u = document.createElement("button"); u.type = "button"; u.textContent = "Forget my messages";
      u.addEventListener("click", function () { if (raw) { model = new Model(JSON.parse(raw)); taught = [0, 0]; teachMsg.textContent = "Back to the model trained on the SMS collection only."; render(); } });
      teachBox.appendChild(u);
    }
    box.addEventListener("input", render);

    function render() {
      if (!model) return;
      var r = model.explain(box.value), m = model.m;
      var pct = (100 * r.p), verdict = r.p >= 0.5 ? "Spam" : "Not spam";
      var shown = pct > 99.99 ? "> 99.99" : pct < 0.01 ? "< 0.01" : pct.toFixed(2);
      var maxAbs = Math.max(1, Math.abs(m.prior_log_odds), Math.max.apply(null, r.rows.map(function (x) { return Math.abs(x.contrib); }).concat([0])));
      function bar(v) {
        var w = Math.min(50, 50 * Math.abs(v) / maxAbs);
        return "<div class='nb-bar'><span class='" + (v >= 0 ? "pos" : "neg") + "' style='" + (v >= 0 ? "left:50%" : "right:50%") + ";width:" + w.toFixed(1) + "%'></span></div>";
      }
      var rows = r.rows.slice().sort(function (a, b) { return Math.abs(b.contrib) - Math.abs(a.contrib); });
      var html = "<div class='nb-verdict " + (r.p >= 0.5 ? "spam" : "ham") + "'>" + verdict + "</div>" +
        "<div>P(spam | message) = <b>" + shown + "%</b></div>" +
        "<div class='nb-pbar'><span style='width:" + pct.toFixed(2) + "%'></span></div>" +
        "<table class='nb-table'><thead><tr><th>Word</th><th title='times the word appears in the spam / normal training messages'>seen in spam / normal</th><th>pushes towards</th><th class='num'>log-odds</th></tr></thead><tbody>" +
        "<tr class='prior'><td><i>start (prior)</i></td><td>" + m.n_train[1] + " / " + m.n_train[0] + " messages</td><td>" + bar(m.prior_log_odds) + "</td><td class='num'>" + m.prior_log_odds.toFixed(2) + "</td></tr>";
      rows.forEach(function (x) {
        html += "<tr><td>" + esc(x.word) + (x.count > 1 ? " ×" + x.count : "") + "</td><td>" + x.spam + " / " + x.ham + "</td><td>" + bar(x.contrib) + "</td><td class='num'>" + (x.contrib >= 0 ? "+" : "") + x.contrib.toFixed(2) + "</td></tr>";
      });
      html += "<tr class='total'><td colspan='3'>total log-odds</td><td class='num'>" + r.logOdds.toFixed(2) + "</td></tr></tbody></table>" +
        "<div class='nb-legend'><span class='neg'></span> towards normal &nbsp; <span class='pos'></span> towards spam</div>";
      if (r.unknown.length) html += "<div class='nb-unknown'>Not in the vocabulary, so ignored: " + r.unknown.map(esc).join(", ") + "</div>";
      if (!r.tokens.length) html += "<div class='nb-unknown'>Type a message: with no words, only the prior is left.</div>";
      out.innerHTML = html;
    }
    fetch("nb-model.json").then(function (res) { return res.text(); }).then(function (txt) {
      raw = txt; var m = JSON.parse(txt);
      model = new Model(m);
      document.getElementById("acc").textContent = (100 * m.test_accuracy).toFixed(1) + "% of " + m.n_test;
      render();
      root.nbDemo = { get model() { return model; }, render: render, teach: teach };
    });
  };
})(typeof window !== "undefined" ? window : this);
