import Foundation
import MereRunKVCache
import MLX
import MLXNN
import MLXFast

/// The recurrent core reuses its physical Qwen weights and has independent
/// attention and GDN caches at each logical visit.
package final class Q35ACEMusicLoop {
    private let target: Q35Model
    private let projection: MLXArray
    private let scale: MLXArray
    private let decay: MLXArray
    private let initialState: MLXArray
    private let orthoEpsilon: Float
    package let depth: Int
    private let schedule: [Int]

    package init(
        config: Q35Config, weights: [String: MLXArray], projection: MLXArray,
        logA: MLXArray, stepBias: MLXArray, initialState: MLXArray,
        orthoEpsilon: Float, depth: Int
    ) throws {
        let text = config.textConfig
        let types = (0..<24).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" }
        guard config.tieWordEmbeddings, text.hiddenSize == 2048, text.numHiddenLayers == 24,
              text.layerTypes == types, text.mlpOnlyLayers.isEmpty, !text.usesMoE, text.intermediateSize == 6144,
              text.attnOutputGate, text.linearNumKeyHeads == 16, text.linearNumValueHeads == 16,
              text.linearKeyHeadDim == 128, text.linearValueHeadDim == 128,
              text.linearConvKernelDim == 4, text.numAttentionHeads == 8,
              text.numKeyValueHeads == 2, text.headDim == 256, text.vocabSize == 280845,
              (1...3).contains(depth) else {
            throw Q35ACEMusicCheckpointError.invalidTensor("loop geometry")
        }
        let target = Q35Model(config: config, asynchronousDecodeBlocks: false)
        var remaining = weights
        try loadACEMusicParameters(
            target, prefix: "", remaining: &remaining, quantize: true, names: target.hybridCheckpointParameters()
        )
        guard remaining.isEmpty else { throw Q35ACEMusicCheckpointError.invalidTensor("unexpected loop weights") }
        self.target = target
        let step = softplus(stepBias.asType(.float32))
        self.scale = step.asType(.bfloat16)
        self.decay = exp(-step * exp(logA.asType(.float32))).asType(.bfloat16)
        self.projection = projection
        self.initialState = initialState
        self.orthoEpsilon = orthoEpsilon
        self.depth = depth
        self.schedule = Self.visits(depth: depth)
        eval(scale, decay, projection, initialState)
    }

    package static func visits(depth: Int) -> [Int] {
        Array(0..<8) + Array(repeating: Array(8..<16), count: depth).flatMap { $0 } + Array(16..<24)
    }

    package func makeCache() -> [Q35LayerCache] {
        schedule.map { index in
            if index % 4 == 3 { return .full(KVCacheSimple()) }
            return .linear(Q35LinearCache())
        }
    }

    package func hidden(_ ids: MLXArray, at start: Int, cache: [Q35LayerCache]) -> MLXArray {
        forward(ids, at: start, cache: cache, taps: [], retainAll: false).hidden
    }

    package func forward(
        _ ids: MLXArray, at start: Int, cache: [Q35LayerCache], taps: Set<Int>, retainAll: Bool, verifying: Bool = false
    ) -> (hidden: MLXArray, features: [Int: MLXArray]) {
        let input = target.embeddings(for: ids)
        let mask = createAttentionMask(h: input, cache: cache[3].fullCache)
        let length = input.dim(1)
        var hidden = input
        var features: [Int: MLXArray] = [:]
        var write = input
        for (visit, physical) in schedule.enumerated() {
            if physical == 8 {
                if visit == 8 {
                    write = matmul(hidden, projection.T) * scale
                    hidden = initialState[start..<(start + length), 0...].expandedDimensions(axis: 0)
                }
                hidden = Self.inject(hidden, write: write, decay: decay, epsilon: orthoEpsilon)
            }
            hidden = target.model.layers[physical](hidden, fullMask: mask, cache: cache[visit], targetVerify: verifying)
            if taps.contains(visit) { features[visit] = hidden }
        }
        return (target.model.norm(retainAll ? hidden : hidden[0..., (length - 1)..<length, 0...]), features)
    }

    package func compactProjection(vocabulary: MLXArray) -> (MLXArray) -> MLXArray {
        let embedding = target.model.embedTokens
        if let packed = embedding as? QuantizedEmbedding {
            let weights = packed.weight[vocabulary]
            let scales = packed.scales[vocabulary]
            let biases = packed.biases?[vocabulary]
            eval([weights, scales] + [biases].compactMap { $0 })
            return { hidden in
                quantizedMM(hidden, weights, scales: scales, biases: biases, transpose: true,
                            groupSize: packed.groupSize, bits: packed.bits, mode: packed.mode)
            }
        }
        let weights = embedding.weight[vocabulary].T
        eval(weights)
        return { matmul($0, weights) }
    }

    package static func inject(_ hidden: MLXArray, write: MLXArray, decay: MLXArray, epsilon: Float) -> MLXArray {
        let retained = (hidden * decay).asType(.float32)
        let anchor = write.asType(.float32)
        let coefficient = (retained * anchor).sum(axis: -1, keepDims: true)
            / (square(anchor).sum(axis: -1, keepDims: true) + epsilon)
        return (retained - coefficient * anchor).asType(hidden.dtype) + write
    }

    package func output(_ hidden: MLXArray) -> MLXArray { target.logits(from: hidden).flattened() }

    package func evaluate(cache: [Q35LayerCache]) {
        eval(cache.flatMap(\.aceMusicState))
    }
}

private extension Q35LayerCache {
    var fullCache: KVCache? {
        if case .full(let cache) = self { return cache }
        return nil
    }

    var aceMusicState: [MLXArray] {
        switch self {
        case .linear(let cache): return [cache.convState, cache.recurrentState].compactMap { $0 }
        case .full(let cache):
            guard let (key, value) = (cache as? KVCacheSimple)?.committedVerificationState else { return [] }
            return [key, value]
        }
    }
}
