/* The ten small CNNs of the CNN arena, built with TensorFlow.js layers (NHWC, input 28 x 28 x 1).
 * Layer by layer the same as the PyTorch models in demo-builds/cnnarena_torch.py and the E6.x notebooks:
 * same names ("_" here = "." there), shapes, parameter counts, padding, initialisation (PyTorch's default
 * uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))) and batch-norm settings (PyTorch momentum 0.1 = TF momentum 0.9, eps 1e-5).
 * Padding is explicit zero padding + "valid" convolution, as in PyTorch (TF's "same" pads stride-2 layers unevenly).
 * Self-written for the Hands-on AI & STEM Teaching Studio. Licence: MIT. Uses TensorFlow.js (Apache-2.0).
 * Works in the browser (window.CnnArenaModels) and in Node (module.exports = function (tf) {...}).
 */
(function (root, make) {
  if (typeof module === "object" && module.exports) module.exports = make;
  else root.CnnArenaModels = make(root.tf);
})(this, function (tf) {
  "use strict";
  var L = tf.layers;

  function uni(fanIn) { var b = 1 / Math.sqrt(fanIn); return tf.initializers.randomUniform({ minval: -b, maxval: b }); }
  function chans(x) { return x.shape[x.shape.length - 1]; }

  function Builder(opts) {
    this.drop = opts && opts.noDropout ? 0 : 0.5;
  }
  Builder.prototype.conv = function (x, name, filters, k, o) {
    o = o || {};
    var fanIn = chans(x) * k * k;
    if (o.pad) x = L.zeroPadding2d({ padding: o.pad, name: name + "_pad" }).apply(x);
    return L.conv2d({ name: name, filters: filters, kernelSize: k, strides: o.stride || 1, padding: "valid", useBias: o.bias !== false,
      activation: o.act || "linear", kernelInitializer: uni(fanIn), biasInitializer: uni(fanIn) }).apply(x);
  };
  Builder.prototype.dwconv = function (x, name, stride, k, bias) {    // depthwise k x k (default 3), padding k // 2, no bias by default
    k = k || 3;
    x = L.zeroPadding2d({ padding: (k - 1) >> 1, name: name + "_pad" }).apply(x);
    return L.depthwiseConv2d({ name: name, kernelSize: k, strides: stride, padding: "valid", depthMultiplier: 1, useBias: !!bias,
      depthwiseInitializer: uni(k * k), biasInitializer: uni(k * k) }).apply(x);
  };
  Builder.prototype.act = function (x, a) { return a === "gelu" ? new GELU({}).apply(x) : L.activation({ activation: a }).apply(x); };
  Builder.prototype.ln = function (x, name) { return new LayerNorm({ name: name }).apply(x); };
  Builder.prototype.mul = function (xs, name) { return new Scale({ name: name }).apply(xs); };
  Builder.prototype.dense = function (x, name, units, act) {
    var fanIn = chans(x);
    return L.dense({ name: name, units: units, activation: act || "linear", kernelInitializer: uni(fanIn), biasInitializer: uni(fanIn) }).apply(x);
  };
  Builder.prototype.bn = function (x, name) { return L.batchNormalization({ name: name, momentum: 0.9, epsilon: 1e-5 }).apply(x); };
  Builder.prototype.relu = function (x) { return L.reLU().apply(x); };
  Builder.prototype.maxpool = function (x, k, s) { return L.maxPooling2d({ poolSize: k, strides: s, padding: "valid" }).apply(x); };
  Builder.prototype.avgpool = function (x, k) { return L.averagePooling2d({ poolSize: k, strides: k, padding: "valid" }).apply(x); };
  Builder.prototype.gap = function (x, name) { return L.globalAveragePooling2d(name ? { name: name } : {}).apply(x); };
  Builder.prototype.dropout = function (x) { return this.drop ? L.dropout({ rate: this.drop }).apply(x) : x; };
  Builder.prototype.flatten = function (x) { return L.flatten().apply(x); };
  Builder.prototype.cat = function (xs) { return L.concatenate({ axis: -1 }).apply(xs); };
  Builder.prototype.add = function (xs) { return L.add().apply(xs); };

  // GELU, exact form 0.5 x (1 + erf(x / sqrt 2)) as PyTorch's nn.GELU (TensorFlow.js 3 has no GELU activation)
  class GELU extends tf.layers.Layer {
    call(x) { return tf.tidy(function () { x = Array.isArray(x) ? x[0] : x; return x.mul(0.5).mul(tf.erf(x.div(Math.SQRT2)).add(1)); }); }
    static get className() { return "GELU"; }
  }
  // x * s, with s of shape [batch, 1, 1, C]: the channel weights of a squeeze-and-excitation module
  class Scale extends tf.layers.Layer {
    computeOutputShape(shapes) { return shapes[0]; }
    call(xs) { return tf.tidy(function () { return xs[0].mul(xs[1]); }); }
    static get className() { return "Scale"; }
  }
  // LayerNorm over the last axis (channels), eps 1e-6, as PyTorch's nn.LayerNorm. Written with basic operations because
  // TensorFlow.js's own layerNormalization takes about 0.8 s per training step on WebGL (measured), this one about 5 ms.
  class LayerNorm extends tf.layers.Layer {
    build(shape) {
      var c = shape[shape.length - 1];
      this.gamma = this.addWeight("gamma", [c], "float32", tf.initializers.ones());
      this.beta = this.addWeight("beta", [c], "float32", tf.initializers.zeros());
      this.built = true;
    }
    computeOutputShape(shape) { return shape; }
    call(x) {
      var self = this;
      return tf.tidy(function () {
        x = Array.isArray(x) ? x[0] : x;
        var d = x.sub(x.mean(-1, true)), v = d.square().mean(-1, true);
        return d.mul(v.add(1e-6).rsqrt()).mul(self.gamma.read()).add(self.beta.read());
      });
    }
    static get className() { return "LayerNorm"; }
  }
  tf.serialization.registerClass(GELU); tf.serialization.registerClass(Scale); tf.serialization.registerClass(LayerNorm);

  var ARCH = {};
  ARCH.lenet = function (B, x) {
    x = B.avgpool(B.conv(x, "c1", 6, 5, { pad: 2, act: "sigmoid" }), 2);
    x = B.avgpool(B.conv(x, "c2", 16, 5, { act: "sigmoid" }), 2);
    x = B.dense(B.flatten(x), "f1", 120, "sigmoid");
    return B.dense(B.dense(x, "f2", 84, "sigmoid"), "f3", 10);
  };
  ARCH.alexnet = function (B, x) {
    x = B.maxpool(B.conv(x, "c1", 32, 5, { pad: 2, act: "relu" }), 3, 2);
    x = B.maxpool(B.conv(x, "c2", 64, 3, { pad: 1, act: "relu" }), 3, 2);
    x = B.conv(x, "c3", 96, 3, { pad: 1, act: "relu" });
    x = B.conv(x, "c4", 96, 3, { pad: 1, act: "relu" });
    x = B.maxpool(B.conv(x, "c5", 64, 3, { pad: 1, act: "relu" }), 3, 2);
    x = B.dropout(B.dense(B.flatten(x), "f1", 256, "relu"));
    x = B.dropout(B.dense(x, "f2", 256, "relu"));
    return B.dense(x, "f3", 10);
  };
  ARCH.vgg = function (B, x) {
    [[1, 16], [1, 32], [2, 64], [2, 128]].forEach(function (blk, b) {
      for (var i = 0; i < blk[0]; i++) x = B.conv(x, "b" + (b + 1) + "_convs_" + i, blk[1], 3, { pad: 1, act: "relu" });
      x = B.maxpool(x, 2, 2);
    });
    x = B.dropout(B.dense(B.flatten(x), "f1", 256, "relu"));
    x = B.dropout(B.dense(x, "f2", 256, "relu"));
    return B.dense(x, "f3", 10);
  };
  function nin(B, x, name, c, k, p) {
    x = B.conv(x, name + "_c", c, k, { pad: p, act: "relu" });
    x = B.conv(x, name + "_m1", c, 1, { act: "relu" });
    return B.conv(x, name + "_m2", c, 1, { act: "relu" });
  }
  ARCH.nin = function (B, x) {
    x = B.maxpool(nin(B, x, "n1", 32, 5, 2), 3, 2);
    x = B.maxpool(nin(B, x, "n2", 64, 3, 1), 3, 2);
    x = B.maxpool(nin(B, x, "n3", 96, 3, 1), 3, 2);
    return B.gap(nin(B, B.dropout(x), "n4", 10, 3, 1));
  };
  function inception(B, x, n, c1, c2, c3, c4) {
    var y1 = B.conv(x, n + "_p1", c1, 1, { act: "relu" });
    var y2 = B.conv(B.conv(x, n + "_p2a", c2[0], 1, { act: "relu" }), n + "_p2b", c2[1], 3, { pad: 1, act: "relu" });
    var y3 = B.conv(B.conv(x, n + "_p3a", c3[0], 1, { act: "relu" }), n + "_p3b", c3[1], 5, { pad: 2, act: "relu" });
    // 3x3 max pooling, stride 1, padding 1: inputs are >= 0 (after ReLU), so TF's "same" pooling equals PyTorch's padding
    var y4 = B.conv(L.maxPooling2d({ poolSize: 3, strides: 1, padding: "same" }).apply(x), n + "_p4", c4, 1, { act: "relu" });
    return B.cat([y1, y2, y3, y4]);
  }
  ARCH.googlenet = function (B, x) {
    x = B.maxpool(B.conv(x, "s1", 32, 3, { pad: 1, act: "relu" }), 2, 2);
    x = inception(B, x, "i1", 16, [24, 32], [4, 8], 8);
    x = B.maxpool(inception(B, x, "i2", 32, [32, 48], [8, 24], 16), 2, 2);
    x = inception(B, x, "i3", 48, [32, 64], [8, 16], 16);
    return B.dense(B.gap(x), "f", 10);
  };
  function residual(B, x, n, c, stride, proj) {
    var y = B.relu(B.bn(B.conv(x, n + "_c1", c, 3, { stride: stride, pad: 1 }), n + "_b1"));
    y = B.bn(B.conv(y, n + "_c2", c, 3, { pad: 1 }), n + "_b2");
    return B.relu(B.add([y, proj ? B.conv(x, n + "_c3", c, 1, { stride: stride }) : x]));
  }
  ARCH.resnet = function (B, x) {
    x = B.relu(B.bn(B.conv(x, "s1", 32, 3, { pad: 1 }), "sb"));
    x = residual(B, x, "r1", 32, 1, false);
    x = residual(B, x, "r2", 64, 2, true);
    x = residual(B, x, "r3", 128, 2, true);
    return B.dense(B.gap(x), "f", 10);
  };
  function denseBlock(B, x, n, count, growth) {
    for (var i = 0; i < count; i++) x = B.cat([x, B.conv(B.relu(B.bn(x, n + "_bns_" + i)), n + "_convs_" + i, growth, 3, { pad: 1 })]);
    return x;
  }
  ARCH.densenet = function (B, x) {
    x = B.maxpool(B.relu(B.bn(B.conv(x, "s1", 32, 3, { pad: 1 }), "sb")), 2, 2);
    x = denseBlock(B, x, "d1", 4, 16);
    x = B.avgpool(B.conv(B.relu(B.bn(x, "tb")), "tc", 48, 1), 2);
    x = B.relu(B.bn(denseBlock(B, x, "d2", 4, 16), "fb"));
    return B.dense(B.gap(x), "f", 10);
  };
  function dwsep(B, x, n, c, stride) {
    x = B.relu(B.bn(B.dwconv(x, n + "_dw", stride), n + "_db"));
    return B.relu(B.bn(B.conv(x, n + "_pw", c, 1, { bias: false }), n + "_pb"));
  }
  ARCH.mobilenet = function (B, x) {
    x = B.relu(B.bn(B.conv(x, "s1", 16, 3, { pad: 1, bias: false }), "sb"));
    x = dwsep(B, x, "m1", 32, 1);
    x = dwsep(B, x, "m2", 64, 2);
    x = dwsep(B, x, "m3", 64, 1);
    x = dwsep(B, x, "m4", 128, 2);
    x = dwsep(B, x, "m5", 128, 1);
    return B.dense(B.gap(x), "f", 10);
  };

  // MBConv (MobileNetV2 inverted residual + squeeze-and-excitation, SiLU), as in torchvision's EfficientNet
  function mbconv(B, x, n, cout, t, k, stride) {
    var cin = chans(x), e = cin * t, y = x;
    if (t !== 1) y = B.act(B.bn(B.conv(y, n + "_ex", e, 1, { bias: false }), n + "_eb"), "swish");
    y = B.act(B.bn(B.dwconv(y, n + "_dw", stride, k), n + "_db"), "swish");
    var s = L.reshape({ targetShape: [1, 1, e] }).apply(B.gap(y, n + "_se_pool"));                 // squeeze: one number per channel
    s = B.act(B.conv(s, n + "_se_r", Math.max(1, Math.floor(cin / 4)), 1), "swish");
    s = B.act(B.conv(s, n + "_se_e", e, 1), "sigmoid");                            // excitation: channel weights in (0, 1)
    y = B.bn(B.conv(B.mul([y, s], n + "_se_x"), n + "_pj", cout, 1, { bias: false }), n + "_pb");
    return stride === 1 && cin === cout ? B.add([x, y]) : y;
  }
  ARCH.efficientnet = function (B, x) {
    x = B.act(B.bn(B.conv(x, "s1", 16, 3, { pad: 1, bias: false }), "sb"), "swish");
    x = mbconv(B, x, "b1", 16, 1, 3, 1);
    x = mbconv(B, x, "b2", 24, 6, 3, 2);
    x = mbconv(B, x, "b3", 24, 6, 3, 1);
    x = mbconv(B, x, "b4", 40, 6, 5, 2);
    x = mbconv(B, x, "b5", 40, 6, 5, 1);
    x = B.act(B.bn(B.conv(x, "hc", 160, 1, { bias: false }), "hb"), "swish");
    return B.dense(B.gap(x), "f", 10);
  };
  // ConvNeXt block: depthwise 7x7, LayerNorm, 1x1 expand x4 (as a dense layer per pixel), GELU, 1x1 back, shortcut
  function cnblock(B, x, n) {
    var c = chans(x);
    var y = B.ln(B.dwconv(x, n + "_dw", 1, 7, true), n + "_ln");
    y = B.dense(B.act(B.dense(y, n + "_p1", 4 * c), "gelu"), n + "_p2", c);
    return B.add([x, y]);
  }
  ARCH.convnext = function (B, x) {
    x = B.ln(B.conv(x, "stem", 32, 2, { stride: 2 }), "sl");                       // "patchify" stem: 2x2 patches, 28 -> 14
    x = cnblock(B, x, "s1_0");
    x = B.conv(B.ln(x, "d1_ln"), "d1_c", 64, 2, { stride: 2 });                    // separate downsampling layer: 14 -> 7
    x = cnblock(B, cnblock(B, x, "s2_0"), "s2_1");
    x = B.conv(B.ln(x, "d2_ln"), "d2_c", 128, 2, { stride: 2 });                   // 7 -> 3
    x = cnblock(B, x, "s3_0");
    return B.dense(B.ln(B.gap(x), "hl"), "f", 10);
  };

  var INFO = {
    lenet: { label: "LeNet-5 (1998)", short: "LeNet", note: "Sigmoid activations and average pooling, then three dense layers — the classic design of d2l §7.6." },
    alexnet: { label: "mini-AlexNet (2012)", short: "AlexNet", note: "ReLU, overlapping 3×3 max pooling and dropout in the two big dense layers." },
    vgg: { label: "mini-VGG (2014)", short: "VGG", note: "Only 3×3 convolutions, grouped in blocks that each end with 2×2 max pooling." },
    nin: { label: "NiN (2013)", short: "NiN", note: "Each block = one convolution + two 1×1 convolutions; no dense layers — global average pooling gives the 10 scores." },
    googlenet: { label: "mini-GoogLeNet (2014)", short: "GoogLeNet", note: "Inception blocks: 1×1, 3×3, 5×5 and pooling paths side by side, joined along the channels." },
    resnet: { label: "mini-ResNet (2015)", short: "ResNet", note: "Residual blocks: the block's input is added back to its output (shortcut), with batch normalisation." },
    densenet: { label: "mini-DenseNet (2017)", short: "DenseNet", note: "Dense blocks: every layer receives all earlier feature maps (concatenated); transition layers shrink them." },
    mobilenet: { label: "mini-MobileNet (2017)", short: "MobileNet", note: "Depthwise separable convolutions: a 3×3 filter per channel, then a 1×1 convolution to mix channels." },
    efficientnet: { label: "mini-EfficientNet (2019)", short: "EfficientNet", note: "MBConv blocks: expand 6×, depthwise 3×3 or 5×5, squeeze-and-excitation channel weights, project back; SiLU activations." },
    convnext: { label: "mini-ConvNeXt (2022)", short: "ConvNeXt", note: "A ResNet modernised: 2×2 patch stem, depthwise 7×7, LayerNorm, 4× wider 1×1 layers with GELU, separate downsampling layers." }
  };

  function build(name, opts) {
    var B = new Builder(opts);
    var inp = L.input({ shape: [28, 28, 1], name: "image" });
    return tf.model({ inputs: inp, outputs: ARCH[name](B, inp), name: name });
  }

  /* Rows for the layer table: every layer with weights (or a pooling / joining layer), its output shape and parameters. */
  function summary(model) {
    var rows = [];
    model.layers.forEach(function (l) {
      var cls = l.getClassName();
      if (cls === "InputLayer" || cls === "ZeroPadding2D" || cls === "Dropout" || cls === "Flatten" || cls === "ReLU" || cls === "Activation" || cls === "GELU" || cls === "Reshape") return;
      var shp = l.outputShape;
      rows.push({ name: l.name, type: cls, shape: shp.slice(1), params: l.countParams() });
    });
    return rows;
  }

  return { NAMES: Object.keys(ARCH), INFO: INFO, build: build, summary: summary };
});
