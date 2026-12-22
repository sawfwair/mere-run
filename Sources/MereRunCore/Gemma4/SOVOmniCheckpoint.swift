import AudioSOVTranscribeModel
import Foundation
import MLX
import MLXNN

/// Temporary module hierarchy used to bind the released safetensors names.
final class SOVOmniCheckpoint: Module {
    @ModuleInfo(key: "audio_tower") var encoder: SOVAudioEncoder
    @ModuleInfo(key: "multi_modal_projector") var projector: SOVOmniProjector
    @ModuleInfo(key: "language_model") var decoder: Gemma4TextCausalLM

    init(config: SOVOmniConfig, text: Gemma4TextConfig) {
        _encoder.wrappedValue = SOVAudioEncoder(config: config.audioConfig)
        _projector.wrappedValue = SOVOmniProjector(
            audioWidth: config.audioConfig.dModel, hiddenWidth: config.hiddenSize,
            outputWidth: text.hiddenSize, stackFactor: config.stackFactor
        )
        _decoder.wrappedValue = Gemma4TextCausalLM(config: text)
        super.init()
    }

    func load(root: URL, progress: (@Sendable (ChatProgress) -> Void)?) throws {
        let index = try JSONDecoder().decode(HFSafetensorsIndex.self, from: Data(
            contentsOf: root.appending(path: "model.safetensors.index.json")
        ))
        let expected = checkpointParameterShapes
        try Self.validateIndex(index, expected: expected)
        let byShard = Dictionary(grouping: index.weightMap) { $0.value }
        var packed: [String: MLXArray] = [:]
        for (number, file) in index.shardFilenames.enumerated() {
            try Task.checkCancellation()
            progress?(ChatProgress(stage: .loadingModel, message: "Loading SOV-Omni shard \(number + 1)/\(byShard.count)"))
            let source = try MLX.loadArrays(url: root.appending(path: file))
            var weights: [String: MLXArray] = [:]
            for (name, _) in byShard[file, default: []] {
                guard let tensor = source[name] else { throw Self.invalidTensor(name) }
                let value = Self.convolutionKeys.contains(name) ? contiguous(tensor.transposed(0, 2, 1)) : tensor
                weights[Self.key(name)] = value
            }
            try Self.validate(weights, expected: expected)
            // Materialize reads on their own graph before Metal uses these arrays.
            var dense: [(String, MLXArray)] = []
            for (name, value) in weights {
                try Task.checkCancellation()
                try MLX.checkedEval(value)
                if value.dtype == .uint32 || name.hasSuffix(".scales") || name.hasSuffix(".biases") {
                    packed[name] = value
                } else {
                    dense.append((name, value))
                }
            }
            if !dense.isEmpty {
                try update(parameters: ModuleParameters.unflattened(dense), verify: [.noUnusedKeys, .shapeMismatch])
            }
        }
        if !packed.isEmpty {
            // MLX replaces the decoder's array of layers as one module tree. A single shard
            // covers only some of those layers, so apply module replacements after all shards.
            let packedKeys = Set(packed.keys.filter { $0.hasSuffix(".weight") })
            guard packedKeys == Set(expected.keys.filter(Self.isQuantizableProjection)) else {
                throw Gemma4Error.unsupportedConfiguration("SOV-Omni packed checkpoints require all decoder projections and the tied embedding.")
            }
            try HFSafetensorsWeightsLoader.applyQuantizedWeightsFromArrays(
                packed, to: self, applySVDResiduals: false
            )
        }
    }

    var checkpointParameterShapes: [String: [Int]] {
        Dictionary(uniqueKeysWithValues: parameters().flattened().compactMap { name, value in
            Self.isDerivedOrUnusedGemmaParameter(name) ? nil : (name, value.shape)
        })
    }

    static func validateIndex(_ index: HFSafetensorsIndex, expected: [String: [Int]]) throws {
        let indexed = Set(index.weightMap.keys.filter { !$0.hasSuffix(".scales") && !$0.hasSuffix(".biases") }.map(Self.key))
        guard indexed == Set(expected.keys) else {
            let missing = Set(expected.keys).subtracting(indexed).sorted().prefix(4)
            let extra = indexed.subtracting(expected.keys).sorted().prefix(4)
            throw Gemma4Error.unsupportedConfiguration("SOV-Omni tensors differ from the runtime. Missing \(missing), unexpected \(extra).")
        }
    }

    private static let convolutionKeys: Set<String> = ["audio_tower.conv1.weight", "audio_tower.conv2.weight"]

    static func key(_ name: String) -> String {
        let prefix = "language_model.model."
        return name.hasPrefix(prefix) ? "language_model.language_model." + name.dropFirst(prefix.count) : name
    }

    private static func isDerivedOrUnusedGemmaParameter(_ name: String) -> Bool {
        // Proportional RoPE frequencies are generated from the model configuration.
        if name.hasSuffix(".rope.freqs") || name.hasSuffix(".rope.directFreqs") { return true }
        // Gemma installs placeholder PLE modules even for the released dense 31B model.
        return [".embed_tokens_per_layer.", ".per_layer_model_projection.", ".per_layer_projection_norm.",
         ".per_layer_input_gate.", ".per_layer_projection.", ".post_per_layer_input_norm."].contains {
            name.contains($0)
        }
    }

    private static func invalidTensor(_ name: String) -> Gemma4Error {
        .unsupportedConfiguration("Invalid SOV-Omni checkpoint tensor \(name).")
    }

    private static func isQuantizableProjection(_ name: String) -> Bool {
        name.hasPrefix("language_model.") && (name.hasSuffix(".embed_tokens.weight") || name.hasSuffix("_proj.weight"))
    }

    private static func validate(_ weights: [String: MLXArray], expected: [String: [Int]]) throws {
        for (key, value) in weights {
            if value.dtype == .uint32 {
                try validatePacked(key, value: value, weights: weights, expected: expected)
            } else if key.hasSuffix(".scales") || key.hasSuffix(".biases") {
                let packed = String(key.dropLast(7)) + ".weight"
                guard weights[packed]?.dtype == .uint32 else { throw invalidTensor(key) }
            } else {
                guard expected[key] == value.shape, value.dtype == .bfloat16 || value.dtype == .float32 else {
                    throw invalidTensor(key)
                }
            }
        }
    }

    private static func validatePacked(
        _ key: String, value: MLXArray, weights: [String: MLXArray], expected: [String: [Int]]
    ) throws {
        let name = String(key.dropLast(".weight".count))
        guard isQuantizableProjection(key),
              let shape = expected[key], shape.count == 2, value.ndim == 2,
              let scales = weights[name + ".scales"], scales.ndim == 2,
              let biases = weights[name + ".biases"], biases.shape == scales.shape,
              scales.dtype == .bfloat16, biases.dtype == scales.dtype, shape[1].isMultiple(of: 64),
              scales.shape == [shape[0], shape[1] / 64], value.dim(0) == shape[0],
              [4, 6, 8].contains(where: { value.dim(1) * 32 == shape[1] * $0 }) else {
            throw invalidTensor(key)
        }
    }
}
