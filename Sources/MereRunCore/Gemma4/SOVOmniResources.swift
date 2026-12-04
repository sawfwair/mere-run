import AudioSOVTranscribeModel
import Foundation

public enum SOVOmniResources {
    public static let modelID = ModelResolver.ModelID.sovOmniMini.rawValue
    public static let repository = "salesforce-sovereign-intelligence/SOV-Omni-1-Mini"
    public static let revision = "7afe5258479f60e3a1f00d44070fd8ced82f3bb4"
    public static let mixedModelID = ModelResolver.ModelID.sovOmniMiniMixed.rawValue
    public static let mixedRepository = "Sawfwair/SOV-Omni-1-Mini-MLX-Mixed"
    public static let mixedRevision = "ded87c88090a97e183f0e54c9d2c4f25a0f693aa"
    static let mixedDownloadBytes: Int64 = 21_852_638_069

    static let snapshotPatterns = [
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "preprocessor_config.json", "chat_template.jinja", "model.safetensors.index.json", "model-*.safetensors",
    ]
    static let metadataFiles = [
        "config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.jinja",
    ]
    static let mixedSnapshotPatterns = snapshotPatterns + ["MERERUN_CONVERSION.json", "LICENSE", "NOTICE", "README.md"]

    public static func handles(modelSpec: String) -> Bool {
        managedModelID(for: modelSpec) != nil
    }

    public static func managedModelID(for modelSpec: String) -> String? {
        switch modelSpec.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case modelID, repository.lowercased(): modelID
        case mixedModelID, mixedRepository.lowercased(): mixedModelID
        default: nil
        }
    }

    public static func modelID(at root: URL) -> String {
        hasMixedRecipe(at: root.appending(path: "MERERUN_CONVERSION.json")) ? mixedModelID : modelID
    }

    private static func hasMixedRecipe(at manifestURL: URL) -> Bool {
        struct Conversion: Decodable {
            let recipe: String
        }
        guard let data = try? Data(contentsOf: manifestURL),
              let conversion = try? JSONDecoder().decode(Conversion.self, from: data) else { return false }
        return conversion.recipe == "mixed"
    }

    public static func localModelRoot(for path: String) -> URL? {
        guard !path.isEmpty else { return nil }
        let root = URL(fileURLWithPath: (path as NSString).expandingTildeInPath).standardizedFileURL
        guard let data = try? Data(contentsOf: root.appending(path: "config.json")),
              let config = try? JSONDecoder().decode(SOVOmniConfig.self, from: data),
              config.modelType == "ultravox", config.audioTokenIndex == 258_881,
              config.hiddenSize == 4096, config.stackFactor == 8,
              let text = try? JSONDecoder().decode(Gemma4Config.self, from: data).textConfig,
              text.modelType == "gemma4_text", text.hiddenSize == 5376, text.numHiddenLayers == 60 else { return nil }
        return root
    }

    static func missingFiles(root: URL, fileManager: FileManager, requireMixed: Bool = false) -> [URL] {
        let indexURL = root.appending(path: "model.safetensors.index.json")
        let required = metadataFiles.map { root.appending(path: $0) } + [indexURL]
        let missing = required.filter { !fileManager.fileExists(atPath: $0.path) }
        guard missing.isEmpty else { return missing }
        guard let data = try? Data(contentsOf: indexURL),
              let index = try? JSONDecoder().decode(HFSafetensorsIndex.self, from: data),
              !index.weightMap.isEmpty, index.shardFilenames.allSatisfy(isShardName) else { return [indexURL] }
        if requireMixed {
            let manifest = root.appending(path: "MERERUN_CONVERSION.json")
            guard hasMixedRecipe(at: manifest) else { return [manifest] }
            guard index.weightMap.keys.contains(where: { $0.hasSuffix(".scales") }) else { return [indexURL] }
        }
        return index.shardFilenames.map { root.appending(path: $0) }.filter {
            !fileManager.fileExists(atPath: $0.path)
        }
    }

    static func isShardName(_ name: String) -> Bool {
        name.hasSuffix(".safetensors") && !name.contains("/") && !name.contains("\\")
    }
}

struct SOVOmniConfig: Decodable {
    let modelType: String
    let audioConfig: SOVAudioConfig
    let audioTokenIndex: Int
    let hiddenSize: Int
    let stackFactor: Int
    let projectorActivation: String
    let projectorMidNorm: Bool
    let projectorExtraLayers: Int

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", audioConfig = "audio_config", audioTokenIndex = "audio_token_index"
        case hiddenSize = "hidden_size", stackFactor = "stack_factor", projectorActivation = "projector_act"
        case projectorMidNorm = "projector_ln_mid", projectorExtraLayers = "num_projector_layers"
    }

    func validate(text: Gemma4TextConfig, root: URL) throws {
        guard modelType == "ultravox", audioTokenIndex == 258_881, audioTokenIndex < text.vocabSize,
              audioConfig.dModel == 1280, audioConfig.numMelBins == 128, audioConfig.maxSourcePositions == 1500,
              audioConfig.encoderLayers == 32, audioConfig.encoderAttentionHeads == 20, audioConfig.encoderFFNDim == 5120,
              hiddenSize == 4096, stackFactor == 8, projectorActivation == "swiglu", projectorMidNorm,
              projectorExtraLayers == 0, text.modelType == "gemma4_text",
              text.hiddenSize == 5376, text.numHiddenLayers == 60, text.tieWordEmbeddings,
              text.layerTypes.count == text.numHiddenLayers,
              text.layerTypes.allSatisfy({ $0 == "sliding_attention" || $0 == "full_attention" }),
              !text.enableMoEBlock, text.hiddenSizePerLayerInput == 0 else {
            throw Gemma4Error.unsupportedConfiguration("Unsupported SOV-Omni-1-Mini checkpoint configuration.")
        }
        let url = root.appending(path: "preprocessor_config.json")
        let processor = try JSONDecoder().decode(Processor.self, from: Data(contentsOf: url))
        guard processor.samplingRate == SOVOmniAudio.sampleRate, processor.featureSize == audioConfig.numMelBins,
              processor.sampleCount == SOVOmniAudio.windowSamples, processor.fftSize == 400,
              processor.hopLength == SOVOmniAudio.hopLength, processor.paddingSide == "right",
              processor.paddingValue == 0 else {
            throw Gemma4Error.unsupportedConfiguration("SOV-Omni-1-Mini requires its released Whisper frontend.")
        }
    }

    private struct Processor: Decodable {
        let samplingRate: Int
        let featureSize: Int
        let sampleCount: Int
        let fftSize: Int
        let hopLength: Int
        let paddingSide: String
        let paddingValue: Float

        enum CodingKeys: String, CodingKey {
            case samplingRate = "sampling_rate", featureSize = "feature_size", sampleCount = "n_samples"
            case fftSize = "n_fft", hopLength = "hop_length", paddingSide = "padding_side", paddingValue = "padding_value"
        }
    }
}
