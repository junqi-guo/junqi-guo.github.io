/* Grad-CAM core (Selvaraju et al., 2017), written by the Hands-on AI & STEM Teaching Studio, MIT licence.
 * Works on a Keras-converted TensorFlow.js LayersModel (the TensorSpace models): runs the layers from a chosen layer A to the class
 * scores eagerly, so that tf.grad gives d(score of class c) / dA. Then
 *   alpha_k = mean over positions of the gradient for channel k        (how much channel k matters for class c)
 *   map     = ReLU( sum_k alpha_k * A_k )                               (where those channels fire)
 * Scores are taken before the softmax (for a final Dense layer with softmax we compute kernel·x + bias ourselves).
 * The chosen layer must be a block boundary: every later layer may depend only on it and on later layers.
 * Exports gradcamPrepare(model, layerName) and gradcamRun(prep, x, classIndex) for the browser (window.GradCAM) and Node.
 */
(function (root) {
  "use strict";

  function inboundNames(layer) {
    var node = layer.inboundNodes[0];
    return node ? node.inboundLayers.map(function (l) { return l.name; }) : [];
  }

  function prepare(model, layerName, tfLib) {
    var T = tfLib || root.tf;
    var layers = model.layers, start = -1;
    for (var i = 0; i < layers.length; i++) if (layers[i].name === layerName) start = i;
    if (start < 0) throw new Error("no layer " + layerName);
    var finalLayer = model.outputs[model.outputs.length - 1].sourceLayer;
    var after = [], needed = {}, end = layers.indexOf(finalLayer);
    // keep only the layers after A on the way to the final layer
    needed[finalLayer.name] = true;
    for (var j = end; j > start; j--) {
      var l = layers[j];
      if (!needed[l.name]) continue;
      after.unshift(l);
      inboundNames(l).forEach(function (n) { needed[n] = true; });
    }
    after.forEach(function (l) {
      inboundNames(l).forEach(function (n) {
        if (n !== layerName && !after.some(function (m) { return m.name === n; }))
          throw new Error(layerName + " is not a block boundary: " + l.name + " also reads " + n);
      });
    });
    var feat = T.model({ inputs: model.inputs, outputs: layers[start].output });
    return { tf: T, model: model, layer: layerName, feat: feat, after: after, finalLayer: finalLayer };
  }

  // scores (before softmax) from the activations A of the chosen layer
  function head(prep, A) {
    var T = prep.tf, vals = {};
    vals[prep.layer] = A;
    var out = null;
    prep.after.forEach(function (l) {
      var ins = inboundNames(l).map(function (n) { return vals[n]; });
      var x = ins.length === 1 ? ins[0] : ins, y;
      if (l === prep.finalLayer && l.getClassName() === "Dense" && l.getConfig().activation === "softmax") {
        var w = l.getWeights();
        y = T.add(T.matMul(x, w[0]), w[1]);
      } else {
        y = l.apply(x);
      }
      vals[l.name] = y; out = y;
    });
    return T.reshape(out, [-1]);
  }

  // x: input tensor [1, H, W, 3] (already scaled for the network). Returns {map: Float32Array (h*w), h, w, scores, alpha}
  function run(prep, x, cls) {
    var T = prep.tf;
    return T.tidy(function () {
      var A = prep.feat.predict(x);
      if (Array.isArray(A)) A = A[0];
      var scores = head(prep, A);
      var g = T.grad(function (a) { return T.gather(head(prep, a), [cls]).sum(); })(A);
      var alpha = T.mean(g, [0, 1, 2]);                                  // [channels]
      var cam = T.relu(T.sum(T.mul(A, alpha), -1)).squeeze([0]);          // [h, w]
      var h = cam.shape[0], w = cam.shape[1];
      return { map: cam.dataSync(), h: h, w: w, scores: scores.dataSync(), alpha: alpha.dataSync() };
    });
  }

  // CAM (Zhou et al., 2016) for a network that ends in global average pooling + one linear layer: map = sum_k W[k, c] * A_k.
  // For such a network Grad-CAM at the last convolutional layer gives the same map up to a constant factor; used as a check.
  function cam(prep, x, cls) {
    var T = prep.tf;
    return T.tidy(function () {
      var A = prep.feat.predict(x); if (Array.isArray(A)) A = A[0];
      var W = prep.finalLayer.getWeights()[0];
      W = T.reshape(W, [-1, W.shape[W.shape.length - 1]]);
      var wc = T.squeeze(T.slice(W, [0, cls], [-1, 1]), [1]);
      return T.relu(T.sum(T.mul(A, wc), -1)).squeeze([0]).dataSync();
    });
  }

  var api = { prepare: prepare, run: run, cam: cam };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.GradCAM = api;
})(typeof window !== "undefined" ? window : globalThis);
