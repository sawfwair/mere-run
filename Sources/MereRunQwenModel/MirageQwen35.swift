import Foundation
import MereRunKVCache
import MereRunTensor
import MLX
import MLXFast
import MLXNN

/// The upstream Qwen3.5 MIRAGE checkpoint stores the backbone configuration inside mirage.json.
package struct MirageCheckpointConfig: Decodable {
    package let backbone: String
    package let qwen: Q35Config
    package let systemPrompt: String

    private enum CodingKeys: String, CodingKey {
        case backbone
        case qwen = "hf_config"
        case systemPrompt = "system_prompt"
    }

    package init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        backbone = try container.decode(String.self, forKey: .backbone)
        guard backbone == "qwen3_5" else {
            throw Q35Error.generationFailed("MIRAGE backbone \(backbone); expected qwen3_5.")
        }
        qwen = try container.decode(Q35Config.self, forKey: .qwen)
        systemPrompt = try container.decode(String.self, forKey: .systemPrompt)
    }
}

/// One window of unpositioned, noncausal attention over the current frame.
final class MirageCrossAttention {
    struct KeyValues {
        let keys: MLXArray
        let values: MLXArray
    }

    private let query: Linear
    private let key: Linear
    private let value: Linear
    private let output: Linear
    private let headDim: Int
    private let scale: Float

    init(config: Q35TextConfig, weights: [String: MLXArray], prefix: String) throws {
        headDim = config.headDim
        scale = 1 / sqrt(Float(headDim))
        let width = config.hiddenSize
        let queries = config.numAttentionHeads * headDim
        let keys = config.numKeyValueHeads * headDim
        query = Linear(weight: try MirageWeights.require(weights, prefix + "q_proj.weight", [queries, width]))
        key = Linear(weight: try MirageWeights.require(weights, prefix + "k_proj.weight", [keys, width]))
        value = Linear(weight: try MirageWeights.require(weights, prefix + "v_proj.weight", [keys, width]))
        output = Linear(weight: try MirageWeights.require(weights, prefix + "o_proj.weight", [width, queries]))
    }

    func project(_ image: MLXArray) -> KeyValues {
        KeyValues(keys: splitHeads(key(image)), values: splitHeads(value(image)))
    }

    func callAsFunction(_ text: MLXArray, frame: KeyValues) -> MLXArray {
        let context = MLXFast.scaledDotProductAttention(
            queries: splitHeads(query(text)), keys: frame.keys, values: frame.values, scale: scale, mask: .none
        )
        return output(context.transposed(0, 2, 1, 3).reshaped(1, text.dim(1), -1))
    }

    private func splitHeads(_ rows: MLXArray) -> MLXArray {
        rows.reshaped(1, rows.dim(1), -1, headDim).transposed(0, 2, 1, 3)
    }
}

enum MirageWeights {
    static func require(_ arrays: [String: MLXArray], _ key: String, _ shape: [Int]) throws -> MLXArray {
        guard let weight = arrays[key] else { throw Q35Error.missingFiles([key]) }
        guard weight.shape == shape else {
            throw Q35Error.generationFailed("MIRAGE tensor \(key) has shape \(weight.shape); expected \(shape).")
        }
        return weight
    }

    static func installBackbone(_ model: Q35Model, arrays: [String: MLXArray]) throws {
        var updates: [String: MLXArray] = [:]
        for (key, parameter) in model.hybridCheckpointParameters() {
            let checkpointKey = key.hasPrefix("model.")
                ? "language_model." + key.dropFirst("model.".count) : key
            if key.hasSuffix(".linear_attn.conv1d.weight") {
                let shape = parameter.shape
                let weight = try require(arrays, checkpointKey, [shape[0], shape[2], shape[1]])
                updates[key] = weight.transposed(0, 2, 1)
            } else {
                updates[key] = try require(arrays, checkpointKey, parameter.shape)
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys, .shapeMismatch])
    }

    static func installVision(_ tower: Q35VisionTower, arrays: [String: MLXArray]) throws {
        let rawPrefix = "vision.tower."
        var mapped: [String: MLXArray] = [:]
        for (key, array) in arrays where key.hasPrefix(rawPrefix) {
            let visionKey = "visual." + key.dropFirst(rawPrefix.count)
            for (name, value) in Q35VisionTower.mapVisionWeight(visionKey, array) {
                mapped[name] = value
            }
        }
        try tower.installMappedWeights(mapped, strict: true)
    }
}

/// Text coordinates for one frame inserted after its vision-start token.
struct MirageFrameLayout {
    let image: Range<Int>
    let textPositions: [Int32]
    let nextPosition: Int
    let crossStart: Int

    init(tokenCount: Int, insertion: Int, height: Int, width: Int, position: Int) {
        let imagePosition = position + insertion
        nextPosition = position + tokenCount + max(height, width)
        crossStart = insertion - 1
        image = insertion..<(insertion + height * width)

        // All three mRoPE axes agree on text. Image rows skip full attention,
        // but the frame still advances the next text position by its longest side.
        let leading = (position..<imagePosition).map(Int32.init)
        let trailing = ((imagePosition + max(height, width))..<nextPosition).map(Int32.init)
        textPositions = leading + trailing
    }
}

package final class MirageQwen35 {
    private let backbone: Q35Model
    private let vision: Q35VisionTower
    private let crossAttention: [MirageCrossAttention?]
    private let structuralEmbedding: MLXArray
    private let structuralHead: MLXArray
    private let structuralBias: MLXArray

    package let vocabularySize: Int
    package let maximumPositions: Int
    package var patchSize: Int { vision.patchSize }
    package var mergeSize: Int { vision.spatialMergeSize }

    package init(config: Q35Config, weightsURL: URL) throws {
        let text = config.textConfig
        guard config.modelType == "qwen3_5", let visionConfig = config.visionConfig,
              text.layerTypes.count == text.numHiddenLayers,
              text.layerTypes.allSatisfy({ ["linear_attention", "full_attention"].contains($0) }),
              !text.usesMoE, text.mlpOnlyLayers.isEmpty, config.quantization == nil,
              visionConfig.outHiddenSize == text.hiddenSize, visionConfig.inChannels == 3 else {
            throw Q35Error.generationFailed("MIRAGE requires a released dense Qwen3.5 vision checkpoint.")
        }

        let arrays = try SafetensorsStreamingLoader.loadArrays(url: weightsURL, dtype: .bfloat16)
        let model = Q35Model(config: config, asynchronousDecodeBlocks: false)
        try MirageWeights.installBackbone(model, arrays: arrays)
        model.model.norm.useUnroundedOffset()
        for layer in model.model.layers {
            layer.inputLayerNorm.useUnroundedOffset()
            layer.postAttentionLayerNorm.useUnroundedOffset()
            layer.selfAttention.qNorm.useUnroundedOffset()
            layer.selfAttention.kNorm.useUnroundedOffset()
        }

        crossAttention = try text.layerTypes.enumerated().map { index, type in
            guard type == "full_attention" else { return nil }
            let prefix = "language_model.layers.\(index).self_attn.cross_attn."
            return try MirageCrossAttention(config: text, weights: arrays, prefix: prefix)
        }
        structuralEmbedding = try MirageWeights.require(arrays, "structural.embed", [2, text.hiddenSize])
        structuralHead = try MirageWeights.require(arrays, "structural.head", [2, text.hiddenSize])
        structuralBias = try MirageWeights.require(arrays, "structural.bias", [2])

        let tower = Q35VisionTower(config: config, singleFramePatches: true)
        tower.useCheckpointPositionInterpolation()
        try MirageWeights.installVision(tower, arrays: arrays)
        backbone = model
        vision = tower
        vocabularySize = text.vocabSize
        maximumPositions = text.maxPositionEmbeddings
    }

    package func makeState() -> MirageQwen35State {
        MirageQwen35State(cache: backbone.config.textConfig.layerTypes.map {
            $0 == "linear_attention" ? .linear(Q35LinearCache()) : .full(KVCacheSimple())
        })
    }

    package func encodeFrame(_ pixels: MLXArray) throws -> MLXArray {
        let height = pixels.dim(2) / patchSize
        let width = pixels.dim(3) / patchSize
        let embeddings = try vision.encodeImage(pixelValues: pixels, gridTHW: (1, height, width))
        return embeddings.reshaped(height / mergeSize, width / mergeSize, -1)
    }

    package func prefill(
        _ tokens: [Int], insertion: Int, frame: MLXArray, state: MirageQwen35State
    ) -> MLXArray {
        let layout = MirageFrameLayout(
            tokenCount: tokens.count, insertion: insertion, height: frame.dim(0), width: frame.dim(1),
            position: state.position
        )
        let text = embeddings(tokens)
        let image = frame.reshaped(1, layout.image.count, -1)
        let leading = text[0..., 0..<insertion, 0...]
        let trailing = text[0..., insertion..., 0...]
        let all = MLX.concatenated([leading, image, trailing], axis: 1)
        let positions = MLX.broadcast(MLXArray(layout.textPositions, [1, 1, tokens.count]), to: [3, 1, tokens.count])
        let result = forward(all, positions: positions, layout: layout, state: state)
        state.position = layout.nextPosition
        return result
    }

    package func accept(_ token: Int, state: MirageQwen35State) -> MLXArray {
        let positions = MLXArray([Int32](repeating: Int32(state.position), count: 3), [3, 1, 1])
        let result = forward(embeddings([token]), positions: positions, layout: nil, state: state)
        state.position += 1
        return result
    }

    package func logits(_ hidden: MLXArray) -> MLXArray {
        let base = backbone.logits(from: hidden)
        let structural = MLX.matmul(hidden, structuralHead.T) + structuralBias
        return MLX.concatenated([base, structural], axis: -1)
    }

    private func embeddings(_ tokens: [Int]) -> MLXArray {
        let ids = MLXArray(tokens.map(Int32.init), [1, tokens.count])
        guard tokens.contains(where: { $0 >= vocabularySize }) else { return backbone.embeddings(for: ids) }
        let isStructural = ids .>= vocabularySize
        let base = backbone.embeddings(for: MLX.where(isStructural, 0, ids))
        let special = structuralEmbedding[MLX.where(isStructural, ids - vocabularySize, 0)]
        return MLX.where(isStructural.expandedDimensions(axis: -1), special, base)
    }

    private func forward(
        _ input: MLXArray, positions: MLXArray, layout: MirageFrameLayout?, state: MirageQwen35State
    ) -> MLXArray {
        var hidden = input
        for (index, layer) in backbone.model.layers.enumerated() {
            let attended: MLXArray
            switch state.cache[index] {
            case .linear(let cache):
                // Vision tokens update the fixed-size Gated DeltaNet state just like text.
                attended = layer.linearAttention(layer.inputLayerNorm(hidden), cache: cache)
            case .full(let cache):
                attended = fullAttention(
                    layer, hidden: hidden, positions: positions, layout: layout, cache: cache,
                    cross: crossAttention[index]!, frame: &state.frame[index]
                )
            }
            let residual = hidden + attended
            hidden = residual + layer.mlp(layer.postAttentionLayerNorm(residual))
            if (index + 1).isMultiple(of: 4) { MLX.asyncEval(hidden) }
        }
        let last = hidden[0..., (hidden.dim(1) - 1)..., 0...]
        return backbone.model.norm(last)
    }

    private func fullAttention(
        _ layer: Q35DecoderLayer, hidden: MLXArray, positions: MLXArray, layout: MirageFrameLayout?,
        cache: KVCache, cross: MirageCrossAttention, frame: inout MirageCrossAttention.KeyValues?
    ) -> MLXArray {
        let normalized = layer.inputLayerNorm(hidden)
        guard let layout else {
            let base = layer.selfAttention(normalized, mask: .none, cache: cache, positionIds: positions)
            return base + cross(normalized, frame: frame!)
        }

        let image = normalized[0..., layout.image, 0...]
        let text = MLX.concatenated([normalized[0..., 0..<layout.image.lowerBound, 0...],
                                     normalized[0..., layout.image.upperBound..., 0...]], axis: 1)
        let base = layer.selfAttention(
            text, mask: createAttentionMask(h: text, cache: cache), cache: cache, positionIds: positions
        )
        let frameKV = cross.project(image)
        frame = frameKV
        let crossUpdate = cross(text[0..., layout.crossStart..., 0...], frame: frameKV)
        let window = base[0..., layout.crossStart..., 0...] + crossUpdate
        let beforeImage = layout.image.lowerBound - layout.crossStart
        // Full-attention cache contains just text. Image rows receive the MLP update only.
        return MLX.concatenated([
            base[0..., 0..<layout.crossStart, 0...],
            window[0..., 0..<beforeImage, 0...],
            MLXArray.zeros(image.shape, dtype: hidden.dtype),
            window[0..., beforeImage..., 0...],
        ], axis: 1)
    }
}

package final class MirageQwen35State {
    fileprivate let cache: [Q35LayerCache]
    fileprivate var frame: [MirageCrossAttention.KeyValues?]
    package fileprivate(set) var position = 0

    fileprivate init(cache: [Q35LayerCache]) {
        self.cache = cache
        self.frame = Array(repeating: nil, count: cache.count)
    }

    package func endFrame() {
        frame = Array(repeating: nil, count: cache.count)
    }
}
