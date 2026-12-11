import Foundation
import MereRunKVCache
import MLX
import MLXFast
import MLXNN

/// Qwen layers used by the Flash acoustic towers. The music target owns checkpoint
/// discovery and diffusion. Only the DiT backbone uses reverse scans and refiner attention.
package final class Q35ACEMusicTower {
    private let layers: [Q35ACEMusicBlock]
    private let finalNorm: MLXArray
    private let epsilon: Float

    package init(
        config text: Q35TextConfig,
        weights: [String: MLXArray],
        finalNorm: MLXArray,
        refiners: [Int: Q35ACEMusicRefiner] = [:],
        quantize: Bool = false
    ) throws {
        let config = Q35Config(runtimeTextConfig: text, modelType: "qwen3_5")
        let expectedTypes = (0..<24).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" }
        guard text.layerTypes == expectedTypes, !text.usesMoE, text.attnOutputGate,
              text.linearNumKeyHeads == 16, text.linearNumValueHeads == 16,
              text.linearKeyHeadDim == 128, text.linearValueHeadDim == 128,
              text.linearConvKernelDim == 4, text.numAttentionHeads == 8,
              text.numKeyValueHeads == 2, text.headDim == 256 else {
            throw Q35ACEMusicCheckpointError.invalidTensor("tower geometry")
        }
        var remaining = weights
        self.epsilon = text.rmsNormEps
        self.finalNorm = finalNorm
        self.layers = try text.layerTypes.enumerated().map { index, type in
            let layer = Q35ACEMusicBlock(
                config: config, full: type == "full_attention",
                reverse: !refiners.isEmpty && !index.isMultiple(of: 2),
                refiner: refiners[index]
            )
            try loadACEMusicParameters(layer, prefix: "layers.\(index).", remaining: &remaining, quantize: quantize)
            return layer
        }
        guard remaining.isEmpty else { throw Q35ACEMusicCheckpointError.invalidTensor("unexpected tower weights") }
        eval(finalNorm)
    }

    package func callAsFunction(
        _ input: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        reverse: MLXArray? = nil,
        audioStart: Int = 0,
        valid: MLXArray? = nil
    ) -> MLXArray {
        let hidden = layers.reduce(input) { $1($0, mask: mask, reverse: reverse, audioStart: audioStart, valid: valid) }
        return aceOffsetNorm(hidden, finalNorm, epsilon: epsilon)
    }
}

package struct Q35ACEMusicRefiner {
    let key: MLXArray
    let value: MLXArray
    let scale: MLXArray

    package init(key: MLXArray, value: MLXArray, scale: MLXArray, heads: Int) {
        self.key = key.reshaped(1, 16, heads, 2048 / heads).transposed(0, 2, 1, 3)
        self.value = value.reshaped(1, 16, heads, 2048 / heads).transposed(0, 2, 1, 3)
        self.scale = scale
        eval(self.key, self.value, scale)
    }

    func apply(_ update: MLXArray, query: MLXArray, audioStart: Int, valid: MLXArray?) -> MLXArray {
        let audioQuery = query[0..., audioStart..., 0..., 0...].transposed(0, 2, 1, 3)
        let delta = MLXFast.scaledDotProductAttention(
            queries: audioQuery, keys: key, values: value, scale: 1 / sqrt(Float(audioQuery.dim(-1))), mask: .none
        ).transposed(0, 2, 1, 3).reshaped(update.dim(0), update.dim(1) - audioStart, update.dim(2))
        let audio = update[0..., audioStart..., 0...]
        var residual = (delta.asType(.float32) * scale).asType(audio.dtype)
        if let valid { residual = MLX.where(valid, residual, MLXArray.zeros(like: residual)) }
        return concatenated([update[0..., 0..<audioStart, 0...], audio + residual], axis: 1)
    }
}

private final class Q35ACEMusicBlock: Module {
    @ModuleInfo(key: "self_attn") var full: Q35FullAttention?
    @ModuleInfo(key: "linear_attn") var linear: Q35LinearAttention?
    @ModuleInfo(key: "mlp") var mlp: Q35FeedForward
    @ModuleInfo(key: "input_layernorm") var firstNorm: Q35RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var secondNorm: Q35RMSNorm
    let reverseScan: Bool
    let refiner: Q35ACEMusicRefiner?

    init(config: Q35Config, full: Bool, reverse: Bool, refiner: Q35ACEMusicRefiner?) {
        let text = config.textConfig
        self._full.wrappedValue = full ? Q35FullAttention(config: config, useFloat32NormScale: true) : nil
        self._linear.wrappedValue = full ? nil : Q35LinearAttention(config: config)
        self._mlp.wrappedValue = Q35FeedForward(config: config)
        self._firstNorm.wrappedValue = Q35RMSNorm(
            dimensions: text.hiddenSize, eps: text.rmsNormEps, useFloat32Scale: true, addOffsetInFloat32: true
        )
        self._secondNorm.wrappedValue = Q35RMSNorm(
            dimensions: text.hiddenSize, eps: text.rmsNormEps, useFloat32Scale: true, addOffsetInFloat32: true
        )
        self.reverseScan = reverse
        self.refiner = refiner
        super.init()
    }

    func callAsFunction(
        _ input: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode,
        reverse: MLXArray?, audioStart: Int, valid: MLXArray?
    ) -> MLXArray {
        let x = firstNorm(input)
        let update: MLXArray
        let query: MLXArray?
        if let full {
            update = full(x, mask: mask, cache: nil)
            query = refiner.map { _ in full.aceMusicRefinerQuery(x) }
        } else if let linear {
            let permutation = reverseScan ? reverse : nil
            let ordered = permutation.map { x.take($0, axis: 1) } ?? x
            let (value, q) = linear.aceMusicForward(ordered)
            update = permutation.map { value.take($0, axis: 1) } ?? value
            query = permutation.map { q.take($0, axis: 1) } ?? q
        } else {
            preconditionFailure("ACE Music block requires an attention layer.")
        }
        let refined = if let refiner, let query {
            refiner.apply(update, query: query, audioStart: audioStart, valid: valid)
        } else { update }
        let residual = input + refined
        return residual + mlp(secondNorm(residual))
    }
}

enum Q35ACEMusicCheckpointError: LocalizedError {
    case invalidTensor(String)

    var errorDescription: String? {
        switch self {
        case .invalidTensor(let name): return "ACE Music checkpoint has invalid \(name)."
        }
    }
}

func loadACEMusicParameters(
    _ module: Module, prefix: String, remaining: inout [String: MLXArray],
    quantize pack: Bool, names: [(String, MLXArray)]? = nil
) throws {
    let expectedWeights = names ?? module.parameters().flattened().filter { !$0.0.hasSuffix(".qkNormWeightBF16") }
    let tensors = try expectedWeights.map { key, expected in
        let name = prefix + key
        guard var value = remaining.removeValue(forKey: name), value.dtype == .bfloat16 else {
            throw Q35ACEMusicCheckpointError.invalidTensor(name)
        }
        if key.hasSuffix("conv1d.weight"), value.ndim == 3 { value = value.swappedAxes(1, 2) }
        guard value.shape == expected.shape else { throw Q35ACEMusicCheckpointError.invalidTensor(name) }
        return (key, value)
    }
    module.update(parameters: ModuleParameters.unflattened(tensors))
    let loadedKeys = Set(tensors.map(\.0))
    if pack {
        MLXNN.quantize(model: module, groupSize: 64, bits: 4, mode: .affine) { path, _ in
            loadedKeys.contains(path + ".weight")
        }
    }
    let evaluated = module.parameters().flattened().compactMap { key, array in
        let base = key.split(separator: ".").dropLast().joined(separator: ".")
        return loadedKeys.contains(key) || loadedKeys.contains(base + ".weight") ? array : nil
    }
    eval(evaluated)
}

func aceOffsetNorm(_ value: MLXArray, _ weight: MLXArray, epsilon: Float) -> MLXArray {
    MLXFast.rmsNorm(value.asType(.float32), weight: weight.asType(.float32) + 1, eps: epsilon).asType(value.dtype)
}
