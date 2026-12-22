import Foundation
import MediaIO
import MLX
import MLXNN

typealias Gemma4UnifiedAudioPrompt = Gemma4AudioPrompt<[Float]>

package enum Gemma4UnifiedAudioInput {
    package static let maximumSeconds = 30

    package static func validateInline(_ reference: String) throws {
        guard reference.hasPrefix("data:audio/wav;base64,") || reference.hasPrefix("data:audio/mpeg;base64,") else {
            throw ChatRequestIssue("audio", "Send WAV or MP3 as inline input_audio.")
        }
        _ = try Gemma4ChatAudio.withLocalFile(reference, model: "Gemma4 Unified", duration)
    }

    static func duration(_ url: URL) throws -> Double {
        let seconds: Double
        do {
            seconds = try MediaAudioIO.probe(url).durationSeconds
        } catch let error as MediaIOError {
            if case .missingTool = error { throw error }
            throw ChatRequestIssue("audio", "Gemma4 Unified could not read this recording.")
        }
        guard seconds.isFinite, seconds > 0, seconds <= Double(maximumSeconds) else {
            throw ChatRequestIssue("audio", "Gemma4 Unified requires audio longer than zero and up to \(maximumSeconds) seconds.")
        }
        return seconds
    }
}

extension Gemma4AudioPrompt where Clip == [Float] {
    init(
        messages: [ChatMessage], request: ChatRequest, tokenizer: Gemma4TokenizerAndTemplate,
        config: Gemma4Config, frontend: Gemma4UnifiedAudioConfig, context: Int
    ) throws {
        try frontend.validate()
        guard let soft = config.audioTokenId, let begin = config.boaTokenId, let end = config.eoaTokenId,
              Set([soft, begin, end]).count == 3,
              [soft, begin, end].allSatisfy({ (0..<config.textConfig.vocabSize).contains($0) }) else {
            throw Gemma4Error.unsupportedConfiguration("Gemma4 Unified needs three distinct audio token IDs.")
        }
        let rate = Gemma4UnifiedAudioConfig.sampleRate
        try self.init(messages: messages, request: request, tokenizer: tokenizer, model: "Gemma4 Unified",
                      markers: .init(soft: soft, begin: begin, end: end), context: context) { reference, remaining in
            let clip = try Gemma4ChatAudio.withLocalFile(reference, model: "Gemma4 Unified") { url in
                let duration = try Gemma4UnifiedAudioInput.duration(url)
                guard remaining > 0,
                      duration * Double(rate) <= Double(remaining) * Double(frontend.samplesPerToken) else {
                    throw ChatRequestIssue("audio", "The recording does not fit in the model context.")
                }
                return try MediaAudioIO.decode(url, targetSampleRate: rate, channels: 1).samples
            }
            let count = frontend.tokenCount(for: clip.count)
            let maximumSamples = Gemma4UnifiedAudioInput.maximumSeconds * rate
            guard !clip.isEmpty, clip.count <= maximumSamples, clip.allSatisfy(\.isFinite), count <= remaining else {
                throw ChatRequestIssue("audio", "Gemma4 Unified requires finite audio that fits the duration and context limits.")
            }
            return (clip, count)
        }
    }
}

enum Gemma4UnifiedAudioWeights {
    private static let prefix = "embed_audio.embedding_projection."

    static func load(
        from resources: Gemma4Resources, frontend: Gemma4UnifiedAudioConfig, hiddenSize: Int
    ) throws -> Gemma4UnifiedMultimodalEmbedder {
        var weights: [String: MLXArray] = [:]
        if FileManager.default.fileExists(atPath: resources.modelIndexURL.path) {
            let index = try JSONDecoder().decode(HFSafetensorsIndex.self, from: Data(contentsOf: resources.modelIndexURL))
            let shards = Dictionary(grouping: index.weightMap.filter { projectionParameter($0.key) != nil }, by: \.value)
            for (shard, parameters) in shards {
                let file = resources.rootURL.appending(path: shard)
                let included = Set(parameters.map(\.key))
                let tensors = try SafetensorsStreamingLoader.loadArrays(url: file, where: included.contains)
                try addParameters(tensors, to: &weights)
            }
        } else {
            let tensors = try SafetensorsStreamingLoader.loadArrays(url: resources.modelWeightsURL) {
                projectionParameter($0) != nil
            }
            try addParameters(tensors, to: &weights)
        }
        return try makeProjector(weights: weights, frontend: frontend, hiddenSize: hiddenSize)
    }

    private static func addParameters(_ tensors: [String: MLXArray], to weights: inout [String: MLXArray]) throws {
        for (key, value) in tensors {
            guard let parameter = projectionParameter(key) else { continue }
            guard weights.updateValue(value, forKey: parameter) == nil else {
                throw Gemma4Error.unsupportedConfiguration("Duplicate Gemma4 Unified audio projector tensor \(key).")
            }
        }
    }

    private static func makeProjector(
        weights: [String: MLXArray], frontend: Gemma4UnifiedAudioConfig, hiddenSize: Int
    ) throws -> Gemma4UnifiedMultimodalEmbedder {
        let key = "embedding_projection.weight"
        guard let weight = weights[key] else { throw Gemma4Error.missingFiles([prefix + "weight"]) }
        let width = frontend.samplesPerToken
        let projector = frontend.makeProjector(hiddenSize: hiddenSize)
        if let scales = weights["embedding_projection.scales"], let biases = weights["embedding_projection.biases"] {
            guard width.isMultiple(of: 64), weight.dtype == .uint32, weight.shape == [hiddenSize, width / 8],
                  scales.shape == [hiddenSize, width / 64], biases.shape == scales.shape,
                  scales.dtype.isFloatingPoint, biases.dtype == scales.dtype else {
                throw Gemma4Error.unsupportedConfiguration("Invalid Gemma4 Unified 4-bit audio projector tensors.")
            }
            try MLX.checkedEval(weight, scales, biases)
            try HFSafetensorsWeightsLoader.applyQuantizedWeightsFromArrays(weights, to: projector, groupSize: 64, bits: 4)
        } else {
            guard weights.count == 1, weight.dtype.isFloatingPoint, weight.shape == [hiddenSize, width] else {
                throw Gemma4Error.unsupportedConfiguration("Invalid Gemma4 Unified audio projector weights.")
            }
            try MLX.checkedEval(weight)
            try projector.update(parameters: ModuleParameters.unflattened(weights), verify: [.noUnusedKeys, .shapeMismatch])
        }
        return projector
    }

    private static func projectionParameter(_ key: String) -> String? {
        let name = key.hasPrefix("model.") ? String(key.dropFirst("model.".count)) : key
        guard name.hasPrefix(prefix) else { return nil }
        let parameter = name.dropFirst(prefix.count)
        guard ["weight", "scales", "biases"].contains(parameter) else { return nil }
        return "embedding_projection.\(parameter)"
    }
}

extension Gemma4Generator {
    func unifiedAudioProjection(frontend: Gemma4UnifiedAudioConfig, hiddenSize: Int) throws -> Gemma4UnifiedMultimodalEmbedder {
        if let loadedUnifiedAudioProjection { return loadedUnifiedAudioProjection }
        guard let loadedModelPath else { throw Gemma4Error.modelNotLoaded }
        let resources = Gemma4Resources(rootURL: URL(fileURLWithPath: loadedModelPath))
        let projector = try Gemma4UnifiedAudioWeights.load(from: resources, frontend: frontend, hiddenSize: hiddenSize)
        loadedUnifiedAudioProjection = projector
        return projector
    }
}
