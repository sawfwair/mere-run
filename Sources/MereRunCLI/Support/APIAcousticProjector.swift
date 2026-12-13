import AudioParakeetModel
import Foundation
import MediaIO
import MereRunCore
import MLX

/// Loads and runs a trained `Gemma4AcousticPrefixProjector` alongside the server's resident Parakeet encoder,
/// turning user audio attachments into fixed-length soft-token clips for Gemma 4 text models.
actor APIAcousticProjectorRuntime {
    static let sampleRate = 16_000
    static let maxSamples = 60 * sampleRate
    static let tapLayers = [4, 12]

    let weightsURL: URL
    let configURL: URL
    private let projector: Gemma4AcousticPrefixProjector

    init(weightsPath: String) throws {
        let resolvedWeights = try Self.resolveWeightsURL(from: weightsPath)
        let resolvedConfig = try Self.resolveConfigURL(for: resolvedWeights)
        let configData = try Data(contentsOf: resolvedConfig)
        let config = try JSONDecoder().decode(Gemma4AcousticPrefixProjectorConfig.self, from: configData)
        self.weightsURL = resolvedWeights
        self.configURL = resolvedConfig
        self.projector = try Gemma4AcousticProjectorLoader.loadAcousticPrefix(
            weightsURL: resolvedWeights,
            config: config
        )
    }

    static func resolveWeightsURL(from spec: String, fileManager: FileManager = .default) throws -> URL {
        let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty,
           !trimmed.contains("/"),
           !trimmed.hasPrefix("."),
           let managedRoot = ManagedModelResolver.resolveInstalledModel(id: trimmed) {
            let candidate = Gemma4AcousticProjectorResources(rootURL: managedRoot).weightsURL
            if fileManager.fileExists(atPath: candidate.path) {
                return candidate.standardizedFileURL
            }
        }
        let expanded = URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath).standardizedFileURL
        var isDirectory: ObjCBool = false
        if fileManager.fileExists(atPath: expanded.path, isDirectory: &isDirectory) {
            if isDirectory.boolValue {
                let candidate = Gemma4AcousticProjectorResources(rootURL: expanded).weightsURL
                guard fileManager.fileExists(atPath: candidate.path) else {
                    throw APIRequestValidationError.invalidField(
                        "acoustic-projector",
                        "Missing model.safetensors inside acoustic projector directory \(expanded.path)."
                    )
                }
                return candidate
            }
            return expanded
        }
        if ManagedModelCatalog.spec(for: trimmed)?.validationKind == .gemma4AcousticProjector {
            throw APIRequestValidationError.invalidField(
                "acoustic-projector",
                "Managed acoustic projector '\(trimmed)' is not installed. Run `mere.run model pull \(trimmed)` or pass a local .safetensors path."
            )
        }
        throw APIRequestValidationError.invalidField(
            "acoustic-projector",
            "Acoustic projector weights not found at \(expanded.path)."
        )
    }

    static func resolveConfigURL(for weightsURL: URL) throws -> URL {
        let stemURL = weightsURL.deletingPathExtension()
        let siblingConfig = URL(fileURLWithPath: stemURL.path + ".config.json")
        if FileManager.default.fileExists(atPath: siblingConfig.path) {
            return siblingConfig
        }
        let directoryConfig = weightsURL.deletingLastPathComponent().appending(path: "config.json")
        if FileManager.default.fileExists(atPath: directoryConfig.path) {
            return directoryConfig
        }
        throw APIRequestValidationError.invalidField(
            "acoustic-projector",
            "Missing projector config JSON next to \(weightsURL.lastPathComponent) (expected \(siblingConfig.lastPathComponent) or config.json)."
        )
    }

    func project(
        audioReferences: [String],
        sidecarPool: APISidecarModelPool
    ) async throws -> [ChatAudioSoftTokenClip] {
        var clips: [ChatAudioSoftTokenClip] = []
        clips.reserveCapacity(audioReferences.count)
        for reference in audioReferences {
            try Task.checkCancellation()
            let samples = try Self.decodeMono16k(reference: reference)
            let features = try await sidecarPool.extractParakeetMultiLayer(
                samples: samples,
                tapLayers: Self.tapLayers
            )
            let clip = try await projectFeatures(features)
            clips.append(clip)
        }
        return clips
    }

    private func projectFeatures(_ features: ParakeetMultiLayerOutput) async throws -> ChatAudioSoftTokenClip {
        try await MLXRequestStreams.withStream(isolation: self) {
            await Task.yield()
            try Task.checkCancellation()
            let projected = projector(
                melStats: features.melFrameStats,
                layerTaps: features.stackedTaps
            ).asType(.float32)
            try MLX.checkedEval(projected)
            let tokenCount = projected.dim(1)
            let hiddenSize = projected.dim(2)
            let values = projected.asArray(Float.self)
            return ChatAudioSoftTokenClip(
                tokenCount: tokenCount,
                hiddenSize: hiddenSize,
                float32Values: values
            )
        }
    }

    static func decodeMono16k(reference: String) throws -> [Float] {
        let decoded = try withLocalAudioFile(reference) { url in
            try MediaAudioIO.decode(url, targetSampleRate: Self.sampleRate, channels: 1)
        }
        guard !decoded.samples.isEmpty, decoded.samples.allSatisfy(\.isFinite) else {
            throw ChatRequestIssue("audio", "Acoustic projector requires finite non-empty audio.")
        }
        let clipped = decoded.samples.prefix(Self.maxSamples).map { sample in
            min(max(sample, -1.0), 1.0)
        }
        return clipped
    }

    private static func withLocalAudioFile<Result>(
        _ reference: String,
        _ body: (URL) throws -> Result
    ) throws -> Result {
        if reference.hasPrefix("data:") {
            let parts = reference.split(separator: ",", maxSplits: 1, omittingEmptySubsequences: false)
            let types: [Substring: String] = ["data:audio/wav;base64": "wav", "data:audio/mpeg;base64": "mp3"]
            guard parts.count == 2,
                  let ext = types[parts[0]],
                  let bytes = Data(base64Encoded: String(parts[1])),
                  !bytes.isEmpty else {
                throw ChatRequestIssue("audio", "Inline audio must contain base64-encoded WAV or MP3 data.")
            }
            let fileManager = FileManager.default
            let directory = fileManager.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
            try fileManager.createDirectory(
                at: directory,
                withIntermediateDirectories: false,
                attributes: [.posixPermissions: 0o700]
            )
            defer { try? fileManager.removeItem(at: directory) }
            let url = directory.appending(path: "audio.\(ext)")
            try bytes.write(to: url)
            return try body(url)
        }
        let url: URL
        if let location = URL(string: reference), location.scheme != nil {
            guard location.isFileURL else {
                throw ChatRequestIssue("audio", "Acoustic projector expects a local audio file or inline data URL.")
            }
            url = location
        } else {
            url = URL(fileURLWithPath: reference)
        }
        return try body(url)
    }
}
