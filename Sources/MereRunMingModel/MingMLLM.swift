#if os(macOS)
// Adapted from ming-image-swift (MIT), Copyright (c) 2026 Xocialize.
// BailingMoeV2 (Ling-mini-2.0 shape) — the text LLM inside Ming's BailingMM2 conditioner, translated from
// inclusionAI/Ming-Image@578e21e modeling_bailing_moe_v2.py. Only what image conditioning runs:
// one full-sequence forward (no KV cache, no lm_head, no sampling) returning selected hidden states.
//
//   attention  fused query_key_value → q (16 heads) | k (4) | v (4), stacked (not interleaved); per-head
//              q_norm/k_norm RMSNorm; "video_rope" 3-D RoPE on the first rotary_dim = 64 of 128 dims
//              (NeoX rotate_half); causal; GQA 16/4; scale 1/√head_dim
//   ffn        layer 0 dense SwiGLU (5120); layers ≥ first_k_dense_replace: MoE — 256 routed SwiGLU experts
//              (512) top-8 + 1 shared expert, sigmoid scores + expert_bias (selection only), group-limited
//              top-k (8 groups, top-2 sum, keep 4), weights = UNBIASED scores normalized × 2.5
//   MultiRouter image_gate routes image-patch tokens (the 256 query tokens), gate routes the rest; the
//              checkpoint's audio_gate is never used by an image path and is not loaded
//
// Deliberately NOT mlx-swift-lm's BailingMoe: its group select masks dropped groups with 0 (the
// reference uses −inf; biased scores can be negative) and takes the weights from the BIASED scores.
// Experts are stacked at load and evaluated with the shared routed linear projection.
import Foundation
import MLX
import MLXFast
import MLXNN
import MereRunQwenModel

// MARK: - 3-D "video_rope"

/// Per-token (t, h, w) positions → cos/sin [L, rotaryDim] in f32, laid out exactly like the reference's
/// apply_3d_rotary_pos_emb(rope_type: "video_rope", mrope_section [8, 12, 12]): frequency f < 24 takes
/// h (even f) / w (odd f); f ≥ 24 takes t; the NeoX halves share a frequency (emb = cat(freqs, freqs)).
public enum MingVideoRope {
    public static func invFreq(rotaryDim: Int, theta: Double) -> [Float] {
        // HF default rope: 1 / base^(arange(0, dim, 2).float() / dim), in f32
        (0..<(rotaryDim / 2)).map { i in 1.0 / Float(pow(theta, Double(Float(2 * i) / Float(rotaryDim)))) }
    }

    /// Which position axis (0 = t, 1 = h, 2 = w) feeds frequency f. hwPairs = mrope h+w sections (24).
    static func axis(forFrequency f: Int, hwPairs: Int = 24) -> Int { f < hwPairs ? (f % 2 == 0 ? 1 : 2) : 0 }

    /// positions: 3 × L (t, h, w) → (cos, sin) [L, rotaryDim] f32.
    public static func table(positions: [[Int]], rotaryDim: Int, theta: Double) -> (cos: MLXArray, sin: MLXArray) {
        let inv = invFreq(rotaryDim: rotaryDim, theta: theta)
        let L = positions[0].count, half = rotaryDim / 2
        var c = [Float](repeating: 0, count: L * rotaryDim), s = c
        for l in 0..<L {
            for f in 0..<half {
                let angle = Float(positions[axis(forFrequency: f)][l]) * inv[f]     // f32 outer product
                let (cv, sv) = (Foundation.cos(angle), Foundation.sin(angle))
                c[l * rotaryDim + f] = cv; c[l * rotaryDim + f + half] = cv
                s[l * rotaryDim + f] = sv; s[l * rotaryDim + f + half] = sv
            }
        }
        return (MLXArray(c, [L, rotaryDim]), MLXArray(s, [L, rotaryDim]))
    }

    /// x [B, H, L, D]: NeoX rotation on the first cos.dim(-1) dims, the rest passed through.
    public static func apply(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let r = cos.dim(-1), half = r / 2
        let xr = x[.ellipsis, ..<r], xp = x[.ellipsis, r...]
        let rotated = concatenated([-xr[.ellipsis, half...], xr[.ellipsis, ..<half]], axis: -1)
        let c = cos.asType(x.dtype), s = sin.asType(x.dtype)
        return concatenated([xr * c + rotated * s, xp], axis: -1)
    }
}

// MARK: - layers

public final class MingLLMAttention: Module {
    let nHeads: Int, nKV: Int, headDim: Int
    @ModuleInfo(key: "query_key_value") var qkv: Linear
    @ModuleInfo(key: "dense") var dense: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    init(_ c: MingLLMConfig) {
        nHeads = c.numAttentionHeads; nKV = c.numKeyValueHeads; headDim = c.headDim
        _qkv.wrappedValue = Linear(c.hiddenSize, (nHeads + 2 * nKV) * headDim, bias: c.useQkvBias)
        _dense.wrappedValue = Linear(nHeads * headDim, c.hiddenSize, bias: c.useBias)
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        let qkv = qkv(x).reshaped(B, L, nHeads + 2 * nKV, headDim)
        var q = qkv[0..., 0..., ..<nHeads].transposed(0, 2, 1, 3)
        var k = qkv[0..., 0..., nHeads..<(nHeads + nKV)].transposed(0, 2, 1, 3)
        let v = qkv[0..., 0..., (nHeads + nKV)...].transposed(0, 2, 1, 3)
        q = MingVideoRope.apply(qNorm(q), cos: cos, sin: sin)
        k = MingVideoRope.apply(kNorm(k), cos: cos, sin: sin)
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v,
                                                  scale: 1 / Float(headDim).squareRoot(), mask: .causal)
        return dense(o.transposed(0, 2, 1, 3).reshaped(B, L, nHeads * headDim))
    }
}

/// Feed-forward of one decoder layer: dense SwiGLU or the MultiRouter MoE.
protocol MingLLMFeedForward: Module {
    func forward(_ x: MLXArray, imageMask: MLXArray?) -> MLXArray
}

public final class MingLLMMLP: Module, MingLLMFeedForward {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    init(hidden: Int, intermediate: Int) {
        _gateProj.wrappedValue = Linear(hidden, intermediate, bias: false)
        _upProj.wrappedValue = Linear(hidden, intermediate, bias: false)
        _downProj.wrappedValue = Linear(intermediate, hidden, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { downProj(silu(gateProj(x)) * upProj(x)) }
    func forward(_ x: MLXArray, imageMask: MLXArray?) -> MLXArray { self(x) }
}

public final class MingLLMGate: Module {
    let topK: Int, nGroup: Int, topkGroup: Int, numExperts: Int
    let routedScaling: Float, normTopk: Bool
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "expert_bias") var expertBias: MLXArray

    init(_ c: MingLLMConfig) {
        topK = c.numExpertsPerTok; nGroup = c.nGroup; topkGroup = c.topkGroup; numExperts = c.numExperts
        routedScaling = c.routedScalingFactor; normTopk = c.normTopkProb
        _weight.wrappedValue = zeros([c.numExperts, c.hiddenSize])
        _expertBias.wrappedValue = zeros([c.numExperts])
    }

    /// x [T, hidden] → (expert indices [T, topK] int, weights [T, topK] f32). Reference: logits in f32,
    /// sigmoid, bias added for SELECTION only, group-limited top-k, weights from the unbiased scores.
    /// Unbiased sigmoid scores in f32 [T, E] (the reference casts both operands to f32).
    func scores(_ x: MLXArray) -> MLXArray { sigmoid(matmul(x.asType(.float32), weight.asType(.float32).T)) }

    /// Routing weights for given picks: unbiased scores at `inds`, normalized, × routed scaling.
    func weights(scores: MLXArray, inds: MLXArray) -> MLXArray {
        var w = takeAlong(scores, inds, axis: -1)
        if topK > 1 && normTopk { w = w / (w.sum(axis: -1, keepDims: true) + 1e-20) }
        return w * routedScaling
    }

    func route(_ x: MLXArray) -> (inds: MLXArray, weights: MLXArray) {
        let T = x.dim(0), perGroup = numExperts / nGroup
        let scores = scores(x)
        let choice = scores + expertBias.asType(.float32)
        let groupScores = top(choice.reshaped(T, nGroup, perGroup), k: 2, axis: -1).sum(axis: -1)
        let groupIdx = argPartition(-groupScores, kth: topkGroup - 1, axis: -1)[0..., ..<topkGroup]
        let groupMask = putAlong(zeros([T, nGroup], dtype: .float32), groupIdx, values: MLXArray(Float(1)), axis: -1)
        let expertMask = repeated(groupMask.expandedDimensions(axis: -1), count: perGroup, axis: -1).reshaped(T, numExperts)
        let masked = which(expertMask .> 0, choice, MLXArray(-Float.infinity))
        let inds = argPartition(-masked, kth: topK - 1, axis: -1)[0..., ..<topK]
        return (inds, weights(scores: scores, inds: inds))
    }
}

final class MingExperts: Module {
    @ModuleInfo(key: "gate_proj") var gate: Q35SwitchLinear
    @ModuleInfo(key: "up_proj") var up: Q35SwitchLinear
    @ModuleInfo(key: "down_proj") var down: Q35SwitchLinear

    init(_ config: MingLLMConfig, quantization: MingWeights.QuantizationConfig?) {
        func projection(_ input: Int, _ output: Int) -> Q35SwitchLinear {
            Q35SwitchLinear(
                inputDims: input, outputDims: output, numExperts: config.numExperts,
                groupSize: quantization?.groupSize ?? 64, bits: quantization?.bits ?? 4,
                quantized: quantization != nil, bias: false
            )
        }
        _gate.wrappedValue = projection(config.hiddenSize, config.moeIntermediateSize)
        _up.wrappedValue = projection(config.hiddenSize, config.moeIntermediateSize)
        _down.wrappedValue = projection(config.moeIntermediateSize, config.hiddenSize)
    }

    func callAsFunction(_ input: MLXArray, indices: MLXArray) -> MLXArray {
        let x = input.expandedDimensions(axis: 0)
        let picks = indices.expandedDimensions(axis: 0)
        return down(silu(gate(x, indices: picks)) * up(x, indices: picks), indices: picks).squeezed(axis: 0)
    }
}

public final class MingLLMSparseMoe: Module, MingLLMFeedForward {
    @ModuleInfo(key: "gate") var gate: MingLLMGate
    @ModuleInfo(key: "image_gate") var imageGate: MingLLMGate
    @ModuleInfo(key: "switch_mlp") var switchMLP: MingExperts
    @ModuleInfo(key: "shared_experts") var sharedExperts: MingLLMMLP

    init(_ c: MingLLMConfig, quantization: MingWeights.QuantizationConfig?) {
        precondition(c.routerType == "MultiRouter", "only MultiRouter checkpoints are ported")
        _gate.wrappedValue = MingLLMGate(c)
        _imageGate.wrappedValue = MingLLMGate(c)
        _switchMLP.wrappedValue = MingExperts(c, quantization: quantization)
        _sharedExperts.wrappedValue = MingLLMMLP(hidden: c.hiddenSize, intermediate: c.moeIntermediateSize * c.numSharedExperts)
    }

    /// Parity lane only: the reference's picks [T, topK] (goldens/routes_*). Router ties (saturated
    /// sigmoid + bf16 expert_bias) make the pick implementation-defined, so parity is gated
    /// routing-conditioned; weights are still recomputed from this port's own scores.
    public var forcedIndices: MLXArray?

    /// x [B, L, hidden]; imageMask [B, L] bool (image-patch tokens use image_gate).
    func forward(_ x: MLXArray, imageMask: MLXArray?) -> MLXArray {
        let (B, L, H) = (x.dim(0), x.dim(1), x.dim(2))
        let flat = x.reshaped(B * L, H)
        if let forced = forcedIndices {
            var s = gate.scores(flat)
            if let imageMask { s = which(imageMask.reshaped(B * L, 1), imageGate.scores(flat), s) }
            let inds = forced.asType(.int32)
            return combine(flat, inds: inds, w: gate.weights(scores: s, inds: inds), shape: (B, L, H), x: x)
        }
        var (inds, w) = gate.route(flat)
        if let imageMask {
            let (ii, iw) = imageGate.route(flat)
            let m = imageMask.reshaped(B * L, 1)
            inds = which(m, ii, inds)
            w = which(m, iw, w)
        }
        return combine(flat, inds: inds, w: w, shape: (B, L, H), x: x)
    }

    private func combine(_ flat: MLXArray, inds: MLXArray, w: MLXArray, shape: (Int, Int, Int), x: MLXArray) -> MLXArray {
        let y = switchMLP(flat, indices: inds)                                       // [T, topK, H]
        let routed = (y.asType(.float32) * w.expandedDimensions(axis: -1)).sum(axis: 1).asType(x.dtype)
        return routed.reshaped(shape.0, shape.1, shape.2) + sharedExperts(x)
    }
}

public final class MingLLMDecoderLayer: Module {
    @ModuleInfo(key: "attention") var attention: MingLLMAttention
    @ModuleInfo(key: "mlp") var mlp: any MingLLMFeedForward
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ c: MingLLMConfig, index: Int, quantization: MingWeights.QuantizationConfig?) {
        _attention.wrappedValue = MingLLMAttention(c)
        _mlp.wrappedValue = index >= c.firstKDenseReplace
            ? MingLLMSparseMoe(c, quantization: quantization) : MingLLMMLP(hidden: c.hiddenSize, intermediate: c.intermediateSize)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray, imageMask: MLXArray?) -> MLXArray {
        let h = x + attention(inputLayerNorm(x), cos: cos, sin: sin)
        return h + mlp.forward(postAttentionLayerNorm(h), imageMask: imageMask)
    }
}

// MARK: - model

/// BailingMoeV2Model (the `model.model.*` subtree): embeddings → 20 decoder layers → final norm.
public final class MingLLM: Module {
    public let config: MingLLMConfig
    @ModuleInfo(key: "word_embeddings") var wordEmbeddings: Embedding
    @ModuleInfo(key: "layers") var layers: [MingLLMDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ c: MingLLMConfig, quantization: MingWeights.QuantizationConfig?) {
        config = c
        _wordEmbeddings.wrappedValue = Embedding(embeddingCount: c.vocabSize, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0..<c.numHiddenLayers).map { MingLLMDecoderLayer(c, index: $0, quantization: quantization) }
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }

    public func embed(_ ids: MLXArray) -> MLXArray { wordEmbeddings(ids) }

    /// Parity lane only: force per-layer expert picks (layer index → [T, topK]); nil clears.
    public func forceRoutes(_ routes: [Int: MLXArray]?) {
        for (i, layer) in layers.enumerated() {
            (layer.mlp as? MingLLMSparseMoe)?.forcedIndices = routes?[i]
        }
    }

    /// Diagnostics: run layers [from, to) on a given residual stream (+ final norm when to == count).
    public func runLayers(_ h: MLXArray, from: Int, to: Int, positions: [[Int]], imageMask: MLXArray?) -> MLXArray {
        let (cos, sin) = MingVideoRope.table(positions: positions, rotaryDim: config.rotaryDim, theta: config.ropeTheta)
        var h = h
        for i in from..<min(to, layers.count) { h = layers[i](h, cos: cos, sin: sin, imageMask: imageMask) }
        return to > layers.count - 1 && to == layers.count ? norm(h) : h
    }

    /// Diagnostics: the router's picks for layer i on the given (post-attention-norm) input.
    public func routes(layer i: Int, _ x: MLXArray, image: Bool) -> (inds: MLXArray, weights: MLXArray)? {
        guard let moe = layers[i].mlp as? MingLLMSparseMoe else { return nil }
        let flat = x.reshaped(-1, x.dim(-1))
        return image ? moe.imageGate.route(flat) : moe.gate.route(flat)
    }

    /// HF `output_hidden_states` semantics: hs[0] = embeddings, hs[i] = residual stream after i layers,
    /// hs[numLayers] = norm(final). Returns only the requested indices (all others are never kept alive).
    public func hiddenStates(inputsEmbeds: MLXArray, positions: [[Int]], imageMask: MLXArray?,
                             keep: Set<Int>) -> [Int: MLXArray] {
        let (cos, sin) = MingVideoRope.table(positions: positions, rotaryDim: config.rotaryDim, theta: config.ropeTheta)
        var h = inputsEmbeds
        var out: [Int: MLXArray] = [:]
        for (i, layer) in layers.enumerated() {
            if keep.contains(i) { out[i] = h }
            h = layer(h, cos: cos, sin: sin, imageMask: imageMask)
        }
        let n = layers.count
        if keep.contains(n) { out[n] = norm(h) }
        return out
    }
}

// MARK: - diagnostics (gate lane only)

public struct MingRouteMargin: Sendable {
    public let layer: Int, row: Int, image: Bool
    public let groupMargin: Float     // 4th − 5th group score (group selection near-tie when ≈ 0)
    public let expertMargin: Float    // 8th − 9th expert score within the kept groups
}

extension MingLLMGate {
    /// Selection margins per row, on the same f32 scores `route` selects with.
    func margins(_ x: MLXArray) -> (group: MLXArray, expert: MLXArray) {
        let T = x.dim(0), perGroup = numExperts / nGroup
        let scores = sigmoid(matmul(x.asType(.float32), weight.asType(.float32).T))
        let choice = scores + expertBias.asType(.float32)
        let groupScores = top(choice.reshaped(T, nGroup, perGroup), k: 2, axis: -1).sum(axis: -1)
        let gs = sorted(-groupScores, axis: -1)                                   // descending, negated
        let groupMargin = gs[0..., topkGroup] - gs[0..., topkGroup - 1]
        let groupIdx = argPartition(-groupScores, kth: topkGroup - 1, axis: -1)[0..., ..<topkGroup]
        let groupMask = putAlong(zeros([T, nGroup], dtype: .float32), groupIdx, values: MLXArray(Float(1)), axis: -1)
        let expertMask = repeated(groupMask.expandedDimensions(axis: -1), count: perGroup, axis: -1).reshaped(T, numExperts)
        let es = sorted(-which(expertMask .> 0, choice, MLXArray(-Float.infinity)), axis: -1)
        return (groupMargin, es[0..., topK] - es[0..., topK - 1])
    }
}

extension MingLLM {
    /// Run layers [from, to) from residual stream `h` [1, L, H]; at each MoE layer record every row's
    /// router margins for the gate that routes it (image_gate on imageMask rows, gate elsewhere).
    public func routerMargins(_ h: MLXArray, from: Int, to: Int, positions: [[Int]],
                              imageMask: MLXArray) -> (out: MLXArray, margins: [MingRouteMargin]) {
        let (cos, sin) = MingVideoRope.table(positions: positions, rotaryDim: config.rotaryDim, theta: config.ropeTheta)
        let isImage = imageMask.reshaped(-1).asArray(Bool.self)
        var h = h
        var found: [MingRouteMargin] = []
        for i in from..<to {
            let layer = layers[i]
            if let moe = layer.mlp as? MingLLMSparseMoe {
                let a = h + layer.attention(layer.inputLayerNorm(h), cos: cos, sin: sin)
                let flat = layer.postAttentionLayerNorm(a).reshaped(-1, h.dim(-1))
                let (tg, te) = moe.gate.margins(flat), (ig, ie) = moe.imageGate.margins(flat)
                eval(tg, te, ig, ie)
                let (tgh, teh, igh, ieh) = (tg.asArray(Float.self), te.asArray(Float.self), ig.asArray(Float.self), ie.asArray(Float.self))
                for r in 0..<isImage.count {
                    found.append(MingRouteMargin(layer: i, row: r, image: isImage[r],
                                                 groupMargin: isImage[r] ? igh[r] : tgh[r],
                                                 expertMargin: isImage[r] ? ieh[r] : teh[r]))
                }
            }
            h = layer(h, cos: cos, sin: sin, imageMask: imageMask)
            eval(h)
        }
        return (h, found)
    }
}

#endif
