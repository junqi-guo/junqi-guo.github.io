/* "Steer the dot": a small target game written by the Hands-on AI & STEM Teaching Studio (MIT).
   It replaces the Pac-Man game of the original webcam-transfer-learning example (that game's code and sprites are
   not covered by the example's Apache licence). The example calls google.pacman.startGameplay() and
   google.pacman.keyPressed(code) with the arrow-key codes 38 up, 40 down, 37 left, 39 right; this file provides both. */
(function () {
  var COLS = 12, ROWS = 7, CELL = 32, STEP_MS = 300;
  var canvas, ctx, dot, star, score = 0, playing = false, last = 0, lastDir = '';
  var MOVES = {38: [0, -1, 'up'], 40: [0, 1, 'down'], 37: [-1, 0, 'left'], 39: [1, 0, 'right']};

  function newStar() {
    do { star = [Math.floor(Math.random() * COLS), Math.floor(Math.random() * ROWS)]; }
    while (dot && star[0] === dot[0] && star[1] === dot[1]);
  }

  function draw() {
    if (!ctx) return;
    ctx.fillStyle = '#111'; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = '#2a2a2a';
    for (var c = 0; c <= COLS; c++) { ctx.beginPath(); ctx.moveTo(c * CELL + 0.5, 0); ctx.lineTo(c * CELL + 0.5, ROWS * CELL); ctx.stroke(); }
    for (var r = 0; r <= ROWS; r++) { ctx.beginPath(); ctx.moveTo(0, r * CELL + 0.5); ctx.lineTo(COLS * CELL, r * CELL + 0.5); ctx.stroke(); }
    ctx.fillStyle = '#f5c518'; ctx.font = '22px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('★', star[0] * CELL + CELL / 2, star[1] * CELL + CELL / 2 + 1);
    ctx.fillStyle = '#4fc3f7'; ctx.beginPath();
    ctx.arc(dot[0] * CELL + CELL / 2, dot[1] * CELL + CELL / 2, CELL * 0.36, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = '#ddd'; ctx.font = '14px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText('Stars: ' + score + (playing ? '   model says: ' + (lastDir || '…') : '   (train the model, then press PLAY)'), 8, ROWS * CELL + 16);
  }

  function setup() {
    var box = document.getElementById('pacman-container');
    if (!box) return;
    box.innerHTML = '<canvas id="studio-game" aria-label="Steer the dot game: the trained model moves the blue dot towards the star"></canvas>';
    canvas = document.getElementById('studio-game');
    canvas.width = COLS * CELL; canvas.height = ROWS * CELL + 30;
    ctx = canvas.getContext('2d');
    dot = [Math.floor(COLS / 2), Math.floor(ROWS / 2)];
    newStar(); draw();
  }

  window.google = window.google || {};
  window.google.pacman = {
    startGameplay: function () { playing = true; draw(); },
    keyPressed: function (code) {
      var m = MOVES[code];
      if (!m || !playing) return;
      lastDir = m[2];
      var now = performance.now();
      if (now - last < STEP_MS) { draw(); return; }
      last = now;
      dot = [Math.min(COLS - 1, Math.max(0, dot[0] + m[0])), Math.min(ROWS - 1, Math.max(0, dot[1] + m[1]))];
      if (dot[0] === star[0] && dot[1] === star[1]) { score++; newStar(); }
      draw();
    }
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', setup); else setup();
})();
