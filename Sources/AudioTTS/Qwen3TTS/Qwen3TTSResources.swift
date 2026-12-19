import AudioQwen3TTSModel
import Foundation
import AudioCore
import MereRunCore

public struct Qwen3TTSResources: Sendable, Hashable {
    public static let defaultModelId = ManagedModelID.qwen3TTSNano.rawValue
    public static let customVoiceModelId = ManagedModelID.qwen3TTSCustomVoice.rawValue
    public static let sampleRate = 24000
    public static let voiceDesignRepoId = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    public static let customVoiceRepoId = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    public static let defaultRevision = "main"
    public static let supportedModelIds: Set<String> = [defaultModelId, customVoiceModelId]
    /// The named speakers in the published CustomVoice checkpoint's `talker_config.spk_id`. A
    /// local CustomVoice checkpoint can name others; `speakers()` reads the one that runs.
    public static let customVoiceSpeakers = [
        "aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian",
    ]
    public static let snapshotPatterns = [
        "config.json",
        "generation_config.json",
        "merges.txt",
        "model.safetensors",
        "speech_tokenizer/*",
        "tokenizer_config.json",
        "vocab.json",
    ]

    // Special token IDs (from model config)
    public static let ttsBosTokenId = 151672
    public static let ttsEosTokenId = 151673
    public static let ttsPadTokenId = 151671

    // Codec token IDs (within codec vocab 0-3071)
    public static let codecBosId = 2149
    public static let codecEosTokenId = 2150

    // Speech tokenizer configuration (Qwen3TTSTokenizerV2, NOT SNAC)
    // Uses SplitResidualVectorQuantizer with 16 quantizers (1 semantic + 15 acoustic)
    public static let numQuantizers = 16
    public static let codebookSize = 2048
    public static let semanticCodebookSize = 4096

    public var rootURL: URL

    public init(rootURL: URL) {
        self.rootURL = rootURL
    }

    public static func hubFallbackConfig(for modelId: String) -> HubFallbackConfig? {
        switch ManagedModelID.canonicalID(modelId) {
        case customVoiceModelId:
            return HubFallbackConfig(
                repoId: customVoiceRepoId,
                revision: defaultRevision,
                patterns: snapshotPatterns
            )
        case defaultModelId:
            return HubFallbackConfig(
                repoId: voiceDesignRepoId,
                revision: defaultRevision,
                patterns: snapshotPatterns
            )
        default:
            return nil
        }
    }

    // Model weights
    public var modelIndexURL: URL {
        rootURL.appending(path: "model.safetensors.index.json")
    }

    public var modelWeightsURL: URL {
        rootURL.appending(path: "model.safetensors")
    }

    // Speech tokenizer decoder weights (Qwen3TTSTokenizerV2)
    public var speechTokenizerDirURL: URL {
        rootURL.appending(path: "speech_tokenizer")
    }

    public var speakerEncoderDirURL: URL {
        rootURL.appending(path: "speaker_encoder")
    }

    public var speechTokenizerConfigURL: URL {
        speechTokenizerDirURL.appending(path: "config.json")
    }

    public var speechTokenizerWeightsURLs: [URL] {
        return (try? FileManager.default.contentsOfDirectoryResolvingSymlinks(
            at: speechTokenizerDirURL,
            includingPropertiesForKeys: nil
        ))?.filter { $0.pathExtension == "safetensors" } ?? []
    }

    public var speakerEncoderWeightsURLs: [URL] {
        return (try? FileManager.default.contentsOfDirectoryResolvingSymlinks(
            at: speakerEncoderDirURL,
            includingPropertiesForKeys: nil
        ))?.filter { $0.pathExtension == "safetensors" } ?? []
    }

    // Tokenizer - uses BPE format (vocab.json + merges.txt)
    public var tokenizerJSONURL: URL {
        rootURL.appending(path: "tokenizer.json")
    }

    public var vocabJSONURL: URL {
        rootURL.appending(path: "vocab.json")
    }

    public var mergesTxtURL: URL {
        rootURL.appending(path: "merges.txt")
    }

    public var tokenizerConfigURL: URL {
        rootURL.appending(path: "tokenizer_config.json")
    }

    public var addedTokensURL: URL {
        rootURL.appending(path: "added_tokens.json")
    }

    // Model config
    public var configURL: URL {
        rootURL.appending(path: "config.json")
    }

    public var generationConfigURL: URL {
        rootURL.appending(path: "generation_config.json")
    }

    /// The checkpoint's named speakers (`talker_config.spk_id`), sorted. Only a CustomVoice
    /// checkpoint has any.
    public func speakers() throws -> [String] {
        try Qwen3TTSModelConfig.load(from: configURL).talkerConfig.spkId?.keys.sorted() ?? []
    }

    /// The checkpoint's key for `name`, compared without case as upstream does. `nil` when no
    /// speaker is named, or when the checkpoint has none: then `--speaker` has no effect, which
    /// the CLI's capability check already reported.
    public func speaker(named name: String?) throws -> String? {
        guard let name else { return nil }
        let available = try speakers()
        guard !available.isEmpty else { return nil }
        let key = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard available.contains(key) else { throw Qwen3TTSError.unknownSpeaker(name, available: available) }
        return key
    }

    public func validate(fileManager: FileManager = .default) -> [URL] {
        var missing: [URL] = []

        if !fileManager.fileExists(atPath: configURL.path) {
            missing.append(configURL)
        }

        let hasIndex = fileManager.fileExists(atPath: modelIndexURL.path)
        let hasSingle = fileManager.fileExists(atPath: modelWeightsURL.path)
        if !hasIndex && !hasSingle {
            missing.append(modelIndexURL)
        }

        if !fileManager.fileExists(atPath: speechTokenizerConfigURL.path) {
            missing.append(speechTokenizerConfigURL)
        }

        let tokenizerWeights = (try? fileManager.contentsOfDirectoryResolvingSymlinks(
            at: speechTokenizerDirURL,
            includingPropertiesForKeys: nil
        ))?.filter { $0.pathExtension == "safetensors" } ?? []

        if tokenizerWeights.isEmpty {
            missing.append(speechTokenizerDirURL)
        }

        let hasTokenizerJSON = fileManager.fileExists(atPath: tokenizerJSONURL.path)
        let hasVocab = fileManager.fileExists(atPath: vocabJSONURL.path)
        let hasMerges = fileManager.fileExists(atPath: mergesTxtURL.path)
        if !hasTokenizerJSON && !(hasVocab && hasMerges) {
            missing.append(tokenizerJSONURL)
        }

        if !fileManager.fileExists(atPath: tokenizerConfigURL.path) {
            missing.append(tokenizerConfigURL)
        }

        return missing
    }

    public func validate(for voiceMode: TTSVoiceMode, fileManager: FileManager = .default) -> [URL] {
        var missing = validate(fileManager: fileManager)
        if voiceMode == .clone {
            missing.append(contentsOf: validateCloneAssets(fileManager: fileManager))
        }
        return missing
    }

    public func validateCloneAssets(fileManager: FileManager = .default) -> [URL] {
        var missing: [URL] = []

        // Clone path expects tokenizer encoder_config in speech tokenizer config.
        let hasTokenizerEncoderConfig: Bool = {
            guard let data = try? Data(contentsOf: speechTokenizerConfigURL),
                  let config = try? JSONDecoder().decode(Qwen3TTSTokenizerConfig.self, from: data) else {
                return false
            }
            return config.encoderConfig != nil
        }()
        if !hasTokenizerEncoderConfig {
            missing.append(speechTokenizerConfigURL)
        }

        return missing
    }
}
