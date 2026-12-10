#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// Ming DiffusionTransformer — the Z-Image S3-DiT, lifted from z-image-swift
// (PROD/z-image-swift/Sources/ZImage/Transformer.swift; parity-locked there against the Z-Image oracle),
// plus Ming's deltas from inclusionAI/Ming-Image@578e21e diffusion/transformer.py:
//   1. a second caption stream `capFeats2` ([n, dim], already projected by proj_directvlm) that is
//      concatenated AFTER cap_embedder(capFeats): caption = [embed(capFeats) | capFeats2 | pad]
//   2. `alignment_padding_mode`: "zero_masked" (Design) zeroes the pad rows and masks them out of
//      attention (keys) in the noise refiner, the context refiner, and the unified stack;
//      "learned" (Layer) fills them with x_pad_token/cap_pad_token and does not mask them (Z-Image
//      behaviour)
//   3. `axes_lens` from the config (Ming: [20480, 512, 512]; a long caption axis)
//   4. multi-frame output + reference frames (Layer): x [C,F,H,W] with ref [C,Fr,H,W] concatenated on
//      F, positions run along the frame axis, and unpatchify keeps all frames only if multi_frame_output
// Framework deviations inherited from z-image-swift (and mirrored in MingWeights' key remaps):
//   ModuleDict "2-1" → single x_embedder/final_layer; t_embedder.mlp.{0,2} → mlp_in/mlp_out;
//   cap_embedder.{0,1} → cap_embedder_norm/_linear; final_layer.adaLN_modulation.1 → adaLN_linear;
//   the complex freqs_cis become real cos/sin tables built with Double host math.
import Foundation
import MLX
import MLXFast
import MLXNN

public enum MingDiTConstants {
    public static let adalnEmbedDim = 256
    public static let seqMultiOf = 32
    public static let frequencyEmbeddingSize = 256
    public static let maxPeriod: Double = 10000
}

public final class MingTimestepEmbedder: Module {
    @ModuleInfo(key: "mlp_in") var mlpIn: Linear
    @ModuleInfo(key: "mlp_out") var mlpOut: Linear
    let frequencyEmbeddingSize: Int

    public init(outSize: Int, midSize: Int? = nil, frequencyEmbeddingSize: Int = MingDiTConstants.frequencyEmbeddingSize) {
        let mid = midSize ?? outSize
        self._mlpIn.wrappedValue = Linear(frequencyEmbeddingSize, mid, bias: true)
        self._mlpOut.wrappedValue = Linear(mid, outSize, bias: true)
        self.frequencyEmbeddingSize = frequencyEmbeddingSize
    }

    public static func timestepEmbedding(_ t: MLXArray, dim: Int, maxPeriod: Double = MingDiTConstants.maxPeriod) -> MLXArray {
        let half = dim / 2
        let freqs = exp(-Float(Foundation.log(maxPeriod)) * MLXArray(0..<half).asType(.float32) / Float(half))
        let args = t.asType(.float32).expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)
        var embedding = concatenated([cos(args), sin(args)], axis: -1)
        if dim % 2 != 0 { embedding = concatenated([embedding, zeros(like: embedding[0..., ..<1])], axis: -1) }
        return embedding
    }

    public func callAsFunction(_ t: MLXArray) -> MLXArray {
        let tFreq = Self.timestepEmbedding(t, dim: frequencyEmbeddingSize).asType(mlpIn.weight.dtype)
        return mlpOut(silu(mlpIn(tFreq)))
    }
}

public final class MingRMSNorm: Module {
    let eps: Float
    @ModuleInfo var weight: MLXArray
    public init(_ dim: Int, eps: Float = 1e-5) {
        self.eps = eps
        self._weight.wrappedValue = ones([dim])
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray { MLXFast.rmsNorm(x, weight: weight, eps: eps) }
}

public final class MingFeedForward: Module {
    @ModuleInfo var w1: Linear
    @ModuleInfo var w2: Linear
    @ModuleInfo var w3: Linear
    public init(dim: Int, hiddenDim: Int) {
        self._w1.wrappedValue = Linear(dim, hiddenDim, bias: false)
        self._w2.wrappedValue = Linear(hiddenDim, dim, bias: false)
        self._w3.wrappedValue = Linear(dim, hiddenDim, bias: false)
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray { w2(silu(w1(x)) * w3(x)) }
}

/// Real form of the reference's complex rotation: x [B,N,H,D], cos/sin [B,N,D/2].
public func mingApplyRotaryEmb(_ xIn: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let shape = xIn.shape
    let x = xIn.asType(.float32).reshaped(shape[0], shape[1], shape[2], shape[3] / 2, 2)
    let x0 = x[0..., 0..., 0..., 0..., 0]
    let x1 = x[0..., 0..., 0..., 0..., 1]
    let c = cos.expandedDimensions(axis: 2)
    let s = sin.expandedDimensions(axis: 2)
    return stacked([x0 * c - x1 * s, x0 * s + x1 * c], axis: -1).reshaped(shape).asType(xIn.dtype)
}

public final class MingAttention: Module {
    let nHeads: Int, nKVHeads: Int, headDim: Int
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]
    @ModuleInfo(key: "norm_q") var normQ: MingRMSNorm?
    @ModuleInfo(key: "norm_k") var normK: MingRMSNorm?

    public init(dim: Int, nHeads: Int, nKVHeads: Int, qkNorm: Bool = true, eps: Float = 1e-5) {
        self.nHeads = nHeads; self.nKVHeads = nKVHeads; self.headDim = dim / nHeads
        self._toQ.wrappedValue = Linear(dim, nHeads * headDim, bias: false)
        self._toK.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        self._toV.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        self._toOut.wrappedValue = [Linear(nHeads * headDim, dim, bias: false)]
        self._normQ.wrappedValue = qkNorm ? MingRMSNorm(headDim, eps: eps) : nil
        self._normK.wrappedValue = qkNorm ? MingRMSNorm(headDim, eps: eps) : nil
    }

    /// hidden [B,N,dim]; mask: additive [B,1,1,N] or nil; rope cos/sin [B,N,headDim/2].
    public func callAsFunction(_ h: MLXArray, mask: MLXArray?, ropeCos: MLXArray, ropeSin: MLXArray) -> MLXArray {
        let (B, N) = (h.shape[0], h.shape[1])
        var q = toQ(h).reshaped(B, N, nHeads, headDim)
        var k = toK(h).reshaped(B, N, nKVHeads, headDim)
        let v = toV(h).reshaped(B, N, nKVHeads, headDim)
        if let normQ { q = normQ(q) }
        if let normK { k = normK(k) }
        q = mingApplyRotaryEmb(q, cos: ropeCos, sin: ropeSin)
        k = mingApplyRotaryEmb(k, cos: ropeCos, sin: ropeSin)
        let out = MLXFast.scaledDotProductAttention(
            queries: q.transposed(0, 2, 1, 3), keys: k.transposed(0, 2, 1, 3), values: v.transposed(0, 2, 1, 3),
            scale: 1.0 / Foundation.sqrt(Float(headDim)), mask: mask)
        return toOut[0](out.transposed(0, 2, 1, 3).reshaped(B, N, nHeads * headDim))
    }
}

public final class MingTransformerBlock: Module {
    let modulation: Bool
    @ModuleInfo var attention: MingAttention
    @ModuleInfo(key: "feed_forward") var feedForward: MingFeedForward
    @ModuleInfo(key: "attention_norm1") var attentionNorm1: MingRMSNorm
    @ModuleInfo(key: "ffn_norm1") var ffnNorm1: MingRMSNorm
    @ModuleInfo(key: "attention_norm2") var attentionNorm2: MingRMSNorm
    @ModuleInfo(key: "ffn_norm2") var ffnNorm2: MingRMSNorm
    @ModuleInfo(key: "adaLN_modulation") var adaLNModulation: [Linear]?

    public init(dim: Int, nHeads: Int, nKVHeads: Int, normEps: Float, qkNorm: Bool, modulation: Bool) {
        self.modulation = modulation
        self._attention.wrappedValue = MingAttention(dim: dim, nHeads: nHeads, nKVHeads: nKVHeads, qkNorm: qkNorm, eps: normEps)
        self._feedForward.wrappedValue = MingFeedForward(dim: dim, hiddenDim: dim / 3 * 8)
        self._attentionNorm1.wrappedValue = MingRMSNorm(dim, eps: normEps)
        self._ffnNorm1.wrappedValue = MingRMSNorm(dim, eps: normEps)
        self._attentionNorm2.wrappedValue = MingRMSNorm(dim, eps: normEps)
        self._ffnNorm2.wrappedValue = MingRMSNorm(dim, eps: normEps)
        self._adaLNModulation.wrappedValue = modulation
            ? [Linear(min(dim, MingDiTConstants.adalnEmbedDim), 4 * dim, bias: true)] : nil
    }

    public func callAsFunction(_ x: MLXArray, mask: MLXArray?, ropeCos: MLXArray, ropeSin: MLXArray,
                               adalnInput: MLXArray? = nil) -> MLXArray {
        var x = x
        if modulation {
            guard let adalnInput, let adaLN = adaLNModulation else { fatalError("modulated block needs adaln_input") }
            let mod = adaLN[0](adalnInput).expandedDimensions(axis: 1)
            let p = split(mod, parts: 4, axis: 2)
            let (scaleMSA, gateMSA, scaleMLP, gateMLP) = (1.0 + p[0], tanh(p[1]), 1.0 + p[2], tanh(p[3]))
            x = x + gateMSA * attentionNorm2(attention(attentionNorm1(x) * scaleMSA, mask: mask, ropeCos: ropeCos, ropeSin: ropeSin))
            x = x + gateMLP * ffnNorm2(feedForward(ffnNorm1(x) * scaleMLP))
        } else {
            x = x + attentionNorm2(attention(attentionNorm1(x), mask: mask, ropeCos: ropeCos, ropeSin: ropeSin))
            x = x + ffnNorm2(feedForward(ffnNorm1(x)))
        }
        return x
    }
}

public final class MingFinalLayer: Module {
    @ModuleInfo(key: "norm_final") var normFinal: LayerNorm
    @ModuleInfo var linear: Linear
    @ModuleInfo(key: "adaLN_linear") var adaLNLinear: Linear
    public init(hiddenSize: Int, outChannels: Int) {
        self._normFinal.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: 1e-6, affine: false)
        self._linear.wrappedValue = Linear(hiddenSize, outChannels, bias: true)
        self._adaLNLinear.wrappedValue = Linear(min(hiddenSize, MingDiTConstants.adalnEmbedDim), hiddenSize, bias: true)
    }
    public func callAsFunction(_ x: MLXArray, _ c: MLXArray) -> MLXArray {
        let scale = 1.0 + adaLNLinear(silu(c))
        return linear(normFinal(x) * scale.expandedDimensions(axis: 1))
    }
}

/// Plain class (not a Module) so the tables never become parameters. Positions are non-negative
/// (pads use (0,0,0)); tables cover 0..<axesLens per axis, computed in Double then cast to fp32.
public final class MingRopeEmbedder {
    let theta: Double, axesDims: [Int], axesLens: [Int]
    private var cosTables: [MLXArray]?, sinTables: [MLXArray]?
    public init(theta: Double, axesDims: [Int], axesLens: [Int]) {
        precondition(axesDims.count == axesLens.count)
        self.theta = theta; self.axesDims = axesDims; self.axesLens = axesLens
    }
    static func tables(dims: [Int], ends: [Int], theta: Double) -> ([MLXArray], [MLXArray]) {
        var cs: [MLXArray] = [], ss: [MLXArray] = []
        for (d, e) in zip(dims, ends) {
            let half = d / 2
            var c = [Float](repeating: 0, count: e * half), s = [Float](repeating: 0, count: e * half)
            for pos in 0..<e {
                for j in 0..<half {
                    let freq = 1.0 / pow(theta, Double(2 * j) / Double(d))
                    let angle = Float(Double(pos) * freq)       // outer() in f64, polar on f32 angles
                    c[pos * half + j] = Foundation.cos(angle); s[pos * half + j] = Foundation.sin(angle)
                }
            }
            cs.append(MLXArray(c, [e, half])); ss.append(MLXArray(s, [e, half]))
        }
        return (cs, ss)
    }
    /// ids [N, 3] int32 → (cos, sin) [N, sum(dims)/2].
    public func callAsFunction(_ ids: MLXArray) -> (cos: MLXArray, sin: MLXArray) {
        if cosTables == nil { (cosTables, sinTables) = Self.tables(dims: axesDims, ends: axesLens, theta: theta) }
        var cp: [MLXArray] = [], sp: [MLXArray] = []
        for i in 0..<axesDims.count {
            let idx = ids[0..., i]
            cp.append(cosTables![i][idx]); sp.append(sinTables![i][idx])
        }
        return (concatenated(cp, axis: -1), concatenated(sp, axis: -1))
    }
}

struct MingPatchified {
    var tokens: MLXArray       // [paddedLen, dim]
    var posIds: [Int32]        // paddedLen × 3
    var oriLen: Int
    var paddedLen: Int
}

public final class MingDiffusionTransformer: Module {
    public let config: MingDiTConfig
    public let outChannels: Int
    @ModuleInfo(key: "x_embedder") var xEmbedder: Linear
    @ModuleInfo(key: "final_layer") var finalLayer: MingFinalLayer
    @ModuleInfo(key: "noise_refiner") var noiseRefiner: [MingTransformerBlock]
    @ModuleInfo(key: "context_refiner") var contextRefiner: [MingTransformerBlock]
    @ModuleInfo(key: "t_embedder") var tEmbedder: MingTimestepEmbedder
    @ModuleInfo(key: "cap_embedder_norm") var capEmbedderNorm: MingRMSNorm
    @ModuleInfo(key: "cap_embedder_linear") var capEmbedderLinear: Linear
    @ParameterInfo(key: "x_pad_token") var xPadToken: MLXArray?
    @ParameterInfo(key: "cap_pad_token") var capPadToken: MLXArray?
    @ModuleInfo var layers: [MingTransformerBlock]
    let rope: MingRopeEmbedder
    /// Parity taps (gate lane only): called with ("noise_refiner" | "context_refiner" | "layer<i>", [B,L,dim])
    /// at the points the golden generator hooks.
    public var tap: ((String, MLXArray) -> Void)?

    public init(config c: MingDiTConfig) {
        precondition(c.allPatchSize == [2] && c.allFPatchSize == [1], "checkpoints ship one patch config (2-1)")
        self.config = c
        self.outChannels = c.inChannels
        self._xEmbedder.wrappedValue = Linear(2 * 2 * 1 * c.inChannels, c.dim, bias: true)
        self._finalLayer.wrappedValue = MingFinalLayer(hiddenSize: c.dim, outChannels: 2 * 2 * 1 * c.inChannels)
        self._noiseRefiner.wrappedValue = (0..<c.nRefinerLayers).map { _ in
            MingTransformerBlock(dim: c.dim, nHeads: c.nHeads, nKVHeads: c.nKVHeads, normEps: c.normEps, qkNorm: c.qkNorm, modulation: true)
        }
        self._contextRefiner.wrappedValue = (0..<c.nRefinerLayers).map { _ in
            MingTransformerBlock(dim: c.dim, nHeads: c.nHeads, nKVHeads: c.nKVHeads, normEps: c.normEps, qkNorm: c.qkNorm, modulation: false)
        }
        self._tEmbedder.wrappedValue = MingTimestepEmbedder(outSize: min(c.dim, MingDiTConstants.adalnEmbedDim), midSize: 1024)
        self._capEmbedderNorm.wrappedValue = MingRMSNorm(c.capFeatDim, eps: c.normEps)
        self._capEmbedderLinear.wrappedValue = Linear(c.capFeatDim, c.dim, bias: true)
        self._xPadToken.wrappedValue = c.learnedPadding ? zeros([1, c.dim]) : nil
        self._capPadToken.wrappedValue = c.learnedPadding ? zeros([1, c.dim]) : nil
        self._layers.wrappedValue = (0..<c.nLayers).map { _ in
            MingTransformerBlock(dim: c.dim, nHeads: c.nHeads, nKVHeads: c.nKVHeads, normEps: c.normEps, qkNorm: c.qkNorm, modulation: true)
        }
        precondition(c.dim / c.nHeads == c.axesDims.reduce(0, +))
        self.rope = MingRopeEmbedder(theta: c.ropeTheta, axesDims: c.axesDims, axesLens: c.axesLens)
    }

    /// image [C,F,H,W] → [F*Ht*Wt, 4C] ("c f pf h ph w pw -> (f h w) (pf ph pw c)", pF=1, pH=pW=2).
    static func patchify(_ image: MLXArray) -> MLXArray {
        let (C, F, H, W) = (image.shape[0], image.shape[1], image.shape[2], image.shape[3])
        return image.reshaped(C, F, 1, H / 2, 2, W / 2, 2).transposed(1, 3, 5, 2, 4, 6, 0)
            .reshaped(F * (H / 2) * (W / 2), 4 * C)
    }

    func unpatchify(_ x: MLXArray, F: Int, H: Int, W: Int) -> MLXArray {
        let ori = F * (H / 2) * (W / 2)
        var out = x[..<ori].reshaped(F, H / 2, W / 2, 1, 2, 2, outChannels)
            .transposed(6, 0, 3, 1, 4, 2, 5).reshaped(outChannels, F, H, W)
        if !config.multiFrameOutput { out = out[0..., ..<1] }
        return out
    }

    static func grid(_ size: (Int, Int, Int), start: (Int32, Int32, Int32)) -> [Int32] {
        var ids = [Int32](); ids.reserveCapacity(size.0 * size.1 * size.2 * 3)
        for a in 0..<size.0 { for b in 0..<size.1 { for c in 0..<size.2 {
            ids.append(start.0 + Int32(a)); ids.append(start.1 + Int32(b)); ids.append(start.2 + Int32(c))
        } } }
        return ids
    }

    /// Additive key mask [1,1,1,len]: −inf at pad positions (zero_masked) — nil when nothing is masked.
    static func keyMask(len: Int, oriLen: Int, dtype: DType) -> MLXArray? {
        guard oriLen < len else { return nil }
        var host = [Float](repeating: 0, count: len)
        for j in oriLen..<len { host[j] = -Float.infinity }
        return MLXArray(host, [1, 1, 1, len]).asType(dtype)
    }

    /// Batch-level stacking of equal-length items (B=1 in T2I; CFG pairs share shapes).
    static func stack(_ items: [MLXArray]) -> MLXArray { stacked(items, axis: 0) }

    /// x: per-item latents [C,F,H,W]; t: [B] = (1000 − timestep)/1000 (the pipeline's convention);
    /// capFeats: per-item [L1, capFeatDim] (learnable path) or nil; capFeats2: per-item [L2, dim] or nil;
    /// refX: per-item reference latents [C,Fr,H,W] (Layer) or nil. Returns per-item [C,F',H,W].
    public func callAsFunction(_ x: [MLXArray], t: MLXArray, capFeats: [MLXArray?], capFeats2: [MLXArray?],
                               refX: [MLXArray?]? = nil) -> [MLXArray] {
        let bsz = x.count
        let multiOf = MingDiTConstants.seqMultiOf
        let zeroMasked = !config.learnedPadding
        let adaln = tEmbedder(t * config.tScale)
        var xItems: [MingPatchified] = [], capItems: [MingPatchified] = [], sizes: [(Int, Int, Int)] = []

        for i in 0..<bsz {
            // --- caption: [embed(capFeats) | capFeats2 | pad] ---
            var parts: [MLXArray] = []
            if let cf = capFeats[i] { parts.append(capEmbedderLinear(capEmbedderNorm(cf))) }
            if let cf2 = capFeats2[i] { parts.append(cf2.asType(parts.first?.dtype ?? xEmbedder.weight.dtype)) }
            var cap = concatenated(parts, axis: 0)
            let capOri = cap.shape[0]
            let capPad = (multiOf - capOri % multiOf) % multiOf
            if capPad > 0 {
                let padRow: MLXArray = (!zeroMasked && capPadToken != nil)
                    ? tiled(capPadToken!.asType(cap.dtype), repetitions: [capPad, 1])
                    : zeros([capPad, cap.shape[1]], dtype: cap.dtype)
                cap = concatenated([cap, padRow], axis: 0)
            }
            capItems.append(MingPatchified(tokens: cap, posIds: Self.grid((capOri + capPad, 1, 1), start: (1, 0, 0)),
                                           oriLen: capOri, paddedLen: capOri + capPad))
            // --- image (+ reference frames on the frame axis) ---
            var img = x[i]
            if let r = refX?[i] ?? nil { img = concatenated([img, r.asType(img.dtype)], axis: 1) }
            let (F, H, W) = (img.shape[1], img.shape[2], img.shape[3])
            sizes.append((F, H, W))
            let patched = Self.patchify(img)
            let imgOri = patched.shape[0]
            let imgPad = (multiOf - imgOri % multiOf) % multiOf
            var tok = xEmbedder(patched)
            if imgPad > 0 {
                let padRow: MLXArray = (!zeroMasked && xPadToken != nil)
                    ? tiled(xPadToken!.asType(tok.dtype), repetitions: [imgPad, 1])
                    : zeros([imgPad, tok.shape[1]], dtype: tok.dtype)     // zero_masked: x[pad] = 0
                tok = concatenated([tok, padRow], axis: 0)
            }
            var pos = Self.grid((F, H / 2, W / 2), start: (Int32(capOri + capPad + 1), 0, 0))
            if imgPad > 0 { pos.append(contentsOf: [Int32](repeating: 0, count: imgPad * 3)) }
            xItems.append(MingPatchified(tokens: tok, posIds: pos, oriLen: imgOri, paddedLen: imgOri + imgPad))
        }
        precondition(Set(xItems.map(\.paddedLen)).count == 1 && Set(capItems.map(\.paddedLen)).count == 1,
                     "batch items must share shapes (T2I B=1; CFG pairs)")
        let dtype = xItems[0].tokens.dtype
        let adalnInput = adaln.asType(dtype)

        // --- noise refiner over image tokens ---
        var xTok = Self.stack(xItems.map(\.tokens))
        let xRope = rope(MLXArray(xItems[0].posIds, [xItems[0].paddedLen, 3]))
        let (xCos, xSin) = (xRope.cos.expandedDimensions(axis: 0), xRope.sin.expandedDimensions(axis: 0))
        let xMask = zeroMasked ? Self.keyMask(len: xItems[0].paddedLen, oriLen: xItems[0].oriLen, dtype: dtype) : nil
        for layer in noiseRefiner { xTok = layer(xTok, mask: xMask, ropeCos: xCos, ropeSin: xSin, adalnInput: adalnInput) }
        tap?("noise_refiner", xTok)

        // --- context refiner over caption tokens ---
        var capTok = Self.stack(capItems.map(\.tokens)).asType(dtype)
        let cRope = rope(MLXArray(capItems[0].posIds, [capItems[0].paddedLen, 3]))
        let (cCos, cSin) = (cRope.cos.expandedDimensions(axis: 0), cRope.sin.expandedDimensions(axis: 0))
        let cMask = zeroMasked ? Self.keyMask(len: capItems[0].paddedLen, oriLen: capItems[0].oriLen, dtype: dtype) : nil
        for layer in contextRefiner { capTok = layer(capTok, mask: cMask, ropeCos: cCos, ropeSin: cSin) }
        tap?("context_refiner", capTok)

        // --- unified [image, caption] ---
        var uni = concatenated([xTok, capTok], axis: 1)
        let uCos = concatenated([xCos, cCos], axis: 1), uSin = concatenated([xSin, cSin], axis: 1)
        var uMask: MLXArray? = nil
        if zeroMasked {
            let (xl, xo, cl, co) = (xItems[0].paddedLen, xItems[0].oriLen, capItems[0].paddedLen, capItems[0].oriLen)
            if xo < xl || co < cl {
                var host = [Float](repeating: 0, count: xl + cl)
                for j in xo..<xl { host[j] = -Float.infinity }
                for j in co..<cl { host[xl + j] = -Float.infinity }
                uMask = MLXArray(host, [1, 1, 1, xl + cl]).asType(dtype)
            }
        }
        for (i, layer) in layers.enumerated() {
            uni = layer(uni, mask: uMask, ropeCos: uCos, ropeSin: uSin, adalnInput: adalnInput)
            tap?("layer\(i)", uni)
        }
        uni = finalLayer(uni, adalnInput)
        return (0..<bsz).map { i in unpatchify(uni[i], F: sizes[i].0, H: sizes[i].1, W: sizes[i].2) }
    }
}

#endif
