import Foundation
import MLX
import MLXFast
import MLXNN

/// Residual depthwise-separable temporal Conv1d block on Parakeet's 80 ms frame grid
/// (400 ms receptive field at `kernelSize == 5`).
public final class Gemma4DepthwiseTemporalBlock: Module {
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "dwconv") var dwconv: Conv1d
    @ModuleInfo(key: "pw") var pw: Linear

    public init(dim: Int, kernelSize: Int = 5, eps: Float = 1e-6) {
        self._norm.wrappedValue = RMSNorm(dimensions: dim, eps: eps)
        self._dwconv.wrappedValue = Conv1d(
            inputChannels: dim,
            outputChannels: dim,
            kernelSize: kernelSize,
            stride: 1,
            padding: kernelSize / 2,
            groups: dim,
            bias: true
        )
        self._pw.wrappedValue = Linear(dim, dim, bias: false)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = silu(dwconv(norm(x)))
        return x + pw(h)
    }
}

/// Multi-layer acoustic-lexical projector with Conv1d temporal context, learned 2x sub-pixel
/// 80 ms -> 40 ms upsampling, and Dual-RMSNorm SwiGLU output into Gemma 4 space.
public final class Gemma4MultiLayerSubPixelProjector: Module {
    public let config: Gemma4SubPixelProjectorConfig

    @ModuleInfo(key: "tap_norms") var tapNorms: [RMSNorm]?
    @ParameterInfo(key: "layer_logits") var layerLogits: MLXArray?
    @ModuleInfo(key: "mel_norm") var melNorm: RMSNorm?
    @ModuleInfo(key: "acoustic_proj") var acousticProj: Linear?
    @ModuleInfo(key: "acoustic_norm") var acousticNorm: RMSNorm?
    @ModuleInfo(key: "final_norm") var finalNorm: RMSNorm?

    @ModuleInfo(key: "temporal") var temporal: Gemma4DepthwiseTemporalBlock
    @ModuleInfo(key: "sub_norm") var subNorm: RMSNorm
    @ModuleInfo(key: "sub_proj") var subProj: Linear
    @ModuleInfo(key: "sub_post_norm") var subPostNorm: RMSNorm
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "ln_mid") var lnMid: RMSNorm
    @ModuleInfo(key: "linear_2") var linear2: Linear
    @ModuleInfo(key: "ln_out") var lnOut: RMSNorm
    @ParameterInfo(key: "out_scale") var outScale: MLXArray

    public init(config: Gemma4SubPixelProjectorConfig = Gemma4SubPixelProjectorConfig()) throws {
        try config.validate()
        self.config = config

        let fusedDim: Int
        if config.useMultiLayer {
            self._tapNorms.wrappedValue = (0..<config.numTaps).map { _ in
                RMSNorm(dimensions: config.encoderDim, eps: config.rmsNormEps)
            }
            let initLogits: [Float] = (0..<config.numTaps).map { index in
                -0.5 + 0.5 * Float(index)
            }
            self._layerLogits.wrappedValue = MLXArray(initLogits)
            self._melNorm.wrappedValue = RMSNorm(dimensions: config.melStatsDim, eps: config.rmsNormEps)
            self._acousticProj.wrappedValue = Linear(
                config.melStatsDim + config.encoderDim,
                config.acousticDim,
                bias: false
            )
            self._acousticNorm.wrappedValue = RMSNorm(dimensions: config.acousticDim, eps: config.rmsNormEps)
            self._finalNorm.wrappedValue = nil
            fusedDim = config.encoderDim + config.acousticDim
        } else {
            self._tapNorms.wrappedValue = nil
            self._layerLogits.wrappedValue = nil
            self._melNorm.wrappedValue = nil
            self._acousticProj.wrappedValue = nil
            self._acousticNorm.wrappedValue = nil
            self._finalNorm.wrappedValue = RMSNorm(dimensions: config.encoderDim, eps: config.rmsNormEps)
            fusedDim = config.encoderDim
        }

        self._temporal.wrappedValue = Gemma4DepthwiseTemporalBlock(
            dim: fusedDim,
            kernelSize: config.temporalKernelSize,
            eps: config.rmsNormEps
        )
        self._subNorm.wrappedValue = RMSNorm(dimensions: fusedDim, eps: config.rmsNormEps)
        self._subProj.wrappedValue = Linear(fusedDim, 2 * config.subPixelDim, bias: false)
        self._subPostNorm.wrappedValue = RMSNorm(dimensions: config.subPixelDim, eps: config.rmsNormEps)
        self._linear1.wrappedValue = Linear(config.subPixelDim, 2 * config.hiddenDim, bias: false)
        self._lnMid.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
        self._linear2.wrappedValue = Linear(config.hiddenDim, config.outputDim, bias: false)
        self._lnOut.wrappedValue = RMSNorm(dimensions: config.outputDim, eps: config.rmsNormEps)
        self._outScale.wrappedValue = MLXArray([config.initOutScale])
        super.init()
    }

    public func callAsFunction(
        melStats: MLXArray,
        layerTaps: MLXArray,
        targetLength: Int? = nil
    ) -> MLXArray {
        let fused: MLXArray
        if config.useMultiLayer,
           let tapNorms,
           let layerLogits,
           let melNorm,
           let acousticProj,
           let acousticNorm {
            let weights = softmax(layerLogits, axis: 0)
            var normed: [MLXArray] = []
            normed.reserveCapacity(config.numTaps)
            for index in 0..<config.numTaps {
                normed.append(tapNorms[index](layerTaps[index]))
            }
            var lexical = weights[0] * normed[0]
            for index in 1..<config.numTaps {
                lexical = lexical + weights[index] * normed[index]
            }
            let acousticInput = concatenated([melNorm(melStats), normed[0]], axis: -1)
            let acoustic = acousticNorm(silu(acousticProj(acousticInput)))
            fused = concatenated([lexical, acoustic], axis: -1)
        } else if let finalNorm {
            fused = finalNorm(layerTaps[layerTaps.dim(0) - 1])
        } else {
            preconditionFailure("Gemma4MultiLayerSubPixelProjector missing expected normalization modules.")
        }

        let temporalOut = temporal(fused)
        let batch = temporalOut.dim(0)
        let frames = temporalOut.dim(1)
        var upsampled = subProj(subNorm(temporalOut)).reshaped(batch, frames * 2, config.subPixelDim)
        upsampled = alignTemporalLength(upsampled, targetLength: targetLength)

        let post = subPostNorm(silu(upsampled))
        let projected = linear1(post)
        let halves = split(projected, parts: 2, axis: -1)
        let activated = lnMid(halves[0] * silu(halves[1]))
        return lnOut(linear2(activated)) * outScale
    }
}

/// Zero-initialized gated acoustic residual branch reading raw 80 ms log-mel statistics
/// and early FastConformer tap L4 to inject non-speech cues without degrading speech WER.
public final class Gemma4AcousticCueResidual: Module {
    public let config: Gemma4AcousticCueResidualConfig

    @ModuleInfo(key: "mel_norm") var melNorm: RMSNorm
    @ModuleInfo(key: "l4_norm") var l4Norm: RMSNorm
    @ModuleInfo(key: "in_proj") var inProj: Linear
    @ModuleInfo(key: "dwconv") var dwconv: Conv1d
    @ModuleInfo(key: "mid_norm") var midNorm: RMSNorm
    @ModuleInfo(key: "sub_proj") var subProj: Linear
    @ModuleInfo(key: "sub_norm") var subNorm: RMSNorm
    @ModuleInfo(key: "out_proj") var outProj: Linear
    @ParameterInfo(key: "gate") var gate: MLXArray

    public init(config: Gemma4AcousticCueResidualConfig = Gemma4AcousticCueResidualConfig()) throws {
        try config.validate()
        self.config = config
        self._melNorm.wrappedValue = RMSNorm(dimensions: config.melStatsDim, eps: config.rmsNormEps)
        self._l4Norm.wrappedValue = RMSNorm(dimensions: config.encoderDim, eps: config.rmsNormEps)
        self._inProj.wrappedValue = Linear(config.melStatsDim + config.encoderDim, config.midDim, bias: false)
        self._dwconv.wrappedValue = Conv1d(
            inputChannels: config.midDim,
            outputChannels: config.midDim,
            kernelSize: config.temporalKernelSize,
            stride: 1,
            padding: config.temporalKernelSize / 2,
            groups: config.midDim,
            bias: true
        )
        self._midNorm.wrappedValue = RMSNorm(dimensions: config.midDim, eps: config.rmsNormEps)
        self._subProj.wrappedValue = Linear(config.midDim, 2 * config.midDim, bias: false)
        self._subNorm.wrappedValue = RMSNorm(dimensions: config.midDim, eps: config.rmsNormEps)
        self._outProj.wrappedValue = Linear(
            weight: MLXArray.zeros([config.outputDim, config.midDim], dtype: .float32),
            bias: nil
        )
        self._gate.wrappedValue = MLXArray([config.initGate])
        super.init()
    }

    public func callAsFunction(
        melStats: MLXArray,
        layerTaps: MLXArray,
        targetLength: Int? = nil
    ) -> MLXArray {
        let input = concatenated([melNorm(melStats), l4Norm(layerTaps[0])], axis: -1)
        var h = silu(inProj(input))
        h = h + silu(dwconv(midNorm(h)))
        let batch = h.dim(0)
        let frames = h.dim(1)
        var upsampled = subProj(h).reshaped(batch, frames * 2, config.midDim)
        upsampled = alignTemporalLength(upsampled, targetLength: targetLength)
        let delta = outProj(subNorm(silu(upsampled)))
        return tanh(gate) * delta
    }
}

/// Zero-WER-degradation gated sub-pixel projector (`base` lexical stream + `residual` acoustic cue branch).
public final class Gemma4GatedAcousticSubPixelProjector: Module {
    public let config: Gemma4GatedAcousticSubPixelConfig

    @ModuleInfo(key: "base") var base: Gemma4MultiLayerSubPixelProjector
    @ModuleInfo(key: "residual") var residual: Gemma4AcousticCueResidual

    public init(config: Gemma4GatedAcousticSubPixelConfig = Gemma4GatedAcousticSubPixelConfig()) throws {
        try config.validate()
        self.config = config
        self._base.wrappedValue = try Gemma4MultiLayerSubPixelProjector(config: config.base)
        self._residual.wrappedValue = try Gemma4AcousticCueResidual(config: config.residual)
        super.init()
    }

    public func callAsFunction(
        melStats: MLXArray,
        layerTaps: MLXArray,
        targetLength: Int? = nil
    ) -> MLXArray {
        let baseOutput = base(melStats: melStats, layerTaps: layerTaps, targetLength: targetLength)
        let cueDelta = residual(melStats: melStats, layerTaps: layerTaps, targetLength: targetLength)
        return baseOutput + cueDelta
    }
}

/// Perceiver-style fixed-length acoustic prefix projector (`numQueries` soft tokens)
/// attaching Parakeet multi-layer acoustic cues (`[mel_stats, L4, L12]`) to Gemma 4
/// models without a native audio tower (such as Gemma 4 26B-A4B MoE).
public final class Gemma4AcousticPrefixProjector: Module {
    public let config: Gemma4AcousticPrefixProjectorConfig
    private let headDim: Int
    private let attentionScale: Float

    @ModuleInfo(key: "mel_norm") var melNorm: RMSNorm?
    @ModuleInfo(key: "l4_norm") var l4Norm: RMSNorm?
    @ModuleInfo(key: "l12_norm") var l12Norm: RMSNorm?
    @ModuleInfo(key: "l24_norm") var l24Norm: RMSNorm?
    @ModuleInfo(key: "in_proj") var inProj: Linear

    @ModuleInfo(key: "temporal") var temporal: Gemma4DepthwiseTemporalBlock
    @ModuleInfo(key: "kv_norm") var kvNorm: RMSNorm

    @ParameterInfo(key: "queries") var queries: MLXArray
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    @ModuleInfo(key: "ln_pre") var lnPre: RMSNorm
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "ln_mid") var lnMid: RMSNorm
    @ModuleInfo(key: "linear_2") var linear2: Linear
    @ModuleInfo(key: "ln_out") var lnOut: RMSNorm
    @ParameterInfo(key: "out_scale") var outScale: MLXArray

    public init(config: Gemma4AcousticPrefixProjectorConfig = Gemma4AcousticPrefixProjectorConfig()) throws {
        try config.validate()
        self.config = config
        self.headDim = config.hiddenDim / config.numHeads
        self.attentionScale = pow(Float(self.headDim), -0.5)

        if config.useMultiLayer {
            self._melNorm.wrappedValue = RMSNorm(dimensions: config.melStatsDim, eps: config.rmsNormEps)
            self._l4Norm.wrappedValue = RMSNorm(dimensions: config.encoderDim, eps: config.rmsNormEps)
            self._l12Norm.wrappedValue = RMSNorm(dimensions: config.encoderDim, eps: config.rmsNormEps)
            self._l24Norm.wrappedValue = nil
            self._inProj.wrappedValue = Linear(
                config.melStatsDim + 2 * config.encoderDim,
                config.hiddenDim,
                bias: false
            )
        } else {
            self._melNorm.wrappedValue = nil
            self._l4Norm.wrappedValue = nil
            self._l12Norm.wrappedValue = nil
            self._l24Norm.wrappedValue = RMSNorm(dimensions: config.encoderDim, eps: config.rmsNormEps)
            self._inProj.wrappedValue = Linear(config.encoderDim, config.hiddenDim, bias: false)
        }

        self._temporal.wrappedValue = Gemma4DepthwiseTemporalBlock(
            dim: config.hiddenDim,
            kernelSize: config.temporalKernelSize,
            eps: config.rmsNormEps
        )
        self._kvNorm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
        self._queries.wrappedValue = MLXArray.zeros([1, config.numQueries, config.hiddenDim], dtype: .float32)
        self._qNorm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
        self._qProj.wrappedValue = Linear(config.hiddenDim, config.hiddenDim, bias: false)
        self._kProj.wrappedValue = Linear(config.hiddenDim, config.hiddenDim, bias: false)
        self._vProj.wrappedValue = Linear(config.hiddenDim, config.hiddenDim, bias: false)
        self._oProj.wrappedValue = Linear(config.hiddenDim, config.hiddenDim, bias: false)

        let swigluHidden = config.hiddenDim * 2
        self._lnPre.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
        self._linear1.wrappedValue = Linear(config.hiddenDim, 2 * swigluHidden, bias: false)
        self._lnMid.wrappedValue = RMSNorm(dimensions: swigluHidden, eps: config.rmsNormEps)
        self._linear2.wrappedValue = Linear(swigluHidden, config.outputDim, bias: false)
        self._lnOut.wrappedValue = RMSNorm(dimensions: config.outputDim, eps: config.rmsNormEps)
        self._outScale.wrappedValue = MLXArray([config.initOutScale])
        super.init()
    }

    public func callAsFunction(melStats: MLXArray, layerTaps: MLXArray) -> MLXArray {
        let input: MLXArray
        if config.useMultiLayer, let melNorm, let l4Norm, let l12Norm {
            input = concatenated([melNorm(melStats), l4Norm(layerTaps[0]), l12Norm(layerTaps[1])], axis: -1)
        } else if let l24Norm {
            input = l24Norm(layerTaps[layerTaps.dim(0) - 1])
        } else {
            preconditionFailure("Gemma4AcousticPrefixProjector missing expected input norms.")
        }

        let kv = kvNorm(temporal(silu(inProj(input))))
        let batch = kv.dim(0)
        let frames = kv.dim(1)
        let dim = kv.dim(2)

        let batchedQueries = broadcast(queries, to: [batch, config.numQueries, dim])
        let q = qProj(qNorm(batchedQueries))
            .reshaped(batch, config.numQueries, config.numHeads, headDim)
            .transposed(0, 2, 1, 3)
        let k = kProj(kv)
            .reshaped(batch, frames, config.numHeads, headDim)
            .transposed(0, 2, 1, 3)
        let v = vProj(kv)
            .reshaped(batch, frames, config.numHeads, headDim)
            .transposed(0, 2, 1, 3)

        let attended = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: attentionScale,
            mask: .none
        )
        let merged = attended.transposed(0, 2, 1, 3).reshaped(batch, config.numQueries, dim)
        let pooled = batchedQueries + oProj(merged)

        let projected = linear1(lnPre(pooled))
        let halves = split(projected, parts: 2, axis: -1)
        let activated = lnMid(halves[0] * silu(halves[1]))
        return lnOut(linear2(activated)) * outScale
    }
}

/// Strict safetensors weight loader for Gemma 4 acoustic projectors.
public enum Gemma4AcousticProjectorLoader {
    public static func loadGatedSubPixel(
        weightsURL: URL,
        config: Gemma4GatedAcousticSubPixelConfig = Gemma4GatedAcousticSubPixelConfig()
    ) throws -> Gemma4GatedAcousticSubPixelProjector {
        let projector = try Gemma4GatedAcousticSubPixelProjector(config: config)
        try applyWeights(from: weightsURL, to: projector)
        return projector
    }

    public static func loadAcousticPrefix(
        weightsURL: URL,
        config: Gemma4AcousticPrefixProjectorConfig = Gemma4AcousticPrefixProjectorConfig()
    ) throws -> Gemma4AcousticPrefixProjector {
        let projector = try Gemma4AcousticPrefixProjector(config: config)
        try applyWeights(from: weightsURL, to: projector)
        return projector
    }

    public static func applyWeights(from weightsURL: URL, to module: Module) throws {
        let arrays = try MLX.loadArrays(url: weightsURL)
        let pairs = arrays.map { ($0.key, $0.value) }
        try module.update(parameters: ModuleParameters.unflattened(pairs), verify: .all)
    }
}

private func alignTemporalLength(_ tensor: MLXArray, targetLength: Int?) -> MLXArray {
    guard let targetLength else { return tensor }
    let current = tensor.dim(1)
    if current > targetLength {
        return tensor[0..., 0..<targetLength, 0...]
    }
    if current < targetLength {
        let lastFrame = tensor[0..., (current - 1)..., 0...]
        let pad = repeated(lastFrame, count: targetLength - current, axis: 1)
        return concatenated([tensor, pad], axis: 1)
    }
    return tensor
}
