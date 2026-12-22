import ArgumentParser
import Foundation
import MediaIO
import MereRunCore
import MereRunMusic
import MLX

private struct MusicSeparationManifest: Codable {
    struct Source: Codable {
        let path: String
        let sha256: String
        let sampleRate: Int
        let channels: Int
        let frames: Int
    }

    struct Model: Codable {
        let id: String
        let repository: String
        let revision: String
        let license: String
        let weightsSHA256: String
        let computeType: String
    }

    struct Stem: Codable {
        let name: String
        let path: String
        let sha256: String
    }

    let schemaVersion: Int
    let createdAt: String
    let source: Source
    let model: Model
    let chunkSize: Int
    let overlap: Int
    let chunks: Int
    let elapsedSeconds: Double
    let stems: [Stem]
    let manifestPath: String
}

private enum MusicSeparationSelection {
    case bandSplit(RoFormerModelProfile)
    case melBand(MelBandRoFormerProfile)
    case deformer(DeFormerModelProfile)

    static func resolve(modelID: String) throws -> Self {
        if let profile = RoFormerModelProfile.allCases.first(where: { $0.modelID == modelID }) {
            return .bandSplit(profile)
        }
        if let profile = MelBandRoFormerProfile.allCases.first(where: { $0.modelID == modelID }) {
            return .melBand(profile)
        }
        if let profile = DeFormerModelProfile.allCases.first(where: { $0.modelID == modelID }) {
            return .deformer(profile)
        }
        throw RoFormerError.invalidConfiguration("unsupported separation model id \(modelID)")
    }

    var modelID: String {
        switch self {
        case .bandSplit(let profile): profile.modelID
        case .melBand(let profile): profile.modelID
        case .deformer(let profile): profile.modelID
        }
    }

    var resolverID: ModelResolver.ModelID {
        switch self {
        case .bandSplit(.viperX1297): .roFormerViperX1297
        case .bandSplit(.fourStem): .roFormerFourStem
        case .melBand(.dereverb): .melRoFormerDereverb
        case .melBand(.denoise): .melRoFormerDenoise
        case .deformer(.small): .deformerSmall
        case .deformer(.medium): .deformerMedium
        case .deformer(.paper): .deformerPaper
        case .deformer(.paperAdv): .deformerPaperAdv
        }
    }

    var repository: String {
        switch self {
        case .bandSplit, .melBand: RoFormerResources.repository
        case .deformer: DeFormerResources.repository
        }
    }

    var revision: String {
        switch self {
        case .bandSplit, .melBand: RoFormerResources.revision
        case .deformer: DeFormerResources.revision
        }
    }

    var license: String {
        switch self {
        case .bandSplit, .melBand: "MIT"
        case .deformer: DeFormerResources.license
        }
    }

    var weightsPin: ModelArtifactPin {
        switch self {
        case .bandSplit(let profile): profile.weightsPin
        case .melBand(let profile): profile.weightsPin
        case .deformer(let profile): profile.weightsPin
        }
    }

    var supportedDTypes: [String] {
        switch self {
        case .bandSplit, .melBand: ["float16", "float32"]
        case .deformer: ["float16", "bfloat16", "float32"]
        }
    }

    var progressLabel: String {
        switch self {
        case .bandSplit, .melBand: "RoFormer"
        case .deformer: "DeFormer"
        }
    }

    func chunkSize() throws -> Int {
        switch self {
        case .bandSplit(let profile):
            try RoFormerResources.loadBundledConfiguration(profile: profile).chunkSize
        case .melBand(let profile):
            try MelBandRoFormerResources.loadBundledConfiguration(profile: profile).chunkSize
        case .deformer(let profile):
            profile.configuration.segmentSamples
        }
    }

    func defaultOverlap() throws -> Int {
        switch self {
        case .bandSplit(let profile):
            try RoFormerResources.loadBundledConfiguration(profile: profile).overlap
        case .melBand(let profile):
            try MelBandRoFormerResources.loadBundledConfiguration(profile: profile).overlap
        case .deformer(let profile):
            profile.configuration.defaultOverlap
        }
    }
}

struct MusicSeparate: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "separate",
        abstract: "Separate or restore audio with native RoFormer and DeFormer models.",
        discussion: """
        Runs pinned AEmotion RoFormer (MIT) and Meta DeFormer (CC BY-NC 4.0)
        checkpoints entirely locally with native Swift/MLX inference. ViperX
        produces vocals and instrumental; four-stem BS-RoFormer produces drums,
        bass, other, and vocals; MelBand models produce dereverberated or
        denoised audio; DeFormer models produce 12 instrument-family stems
        (drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc,
        keys, sitar, sfx, strings). Output WAVs use 44.1 kHz stereo float
        samples. A provenance manifest is saved and emitted on stdout.

        Examples:
          mere.run model pull music-separate-bs-roformer-viperx-1297
          mere.run music separate ./song.mp3
          mere.run model pull music-separate-bs-roformer-4stem
          mere.run music separate ./song.wav --model music-separate-bs-roformer-4stem
          mere.run model pull music-separate-deformer-m --accept-model-license
          mere.run music separate ./song.wav --model music-separate-deformer-m --dtype bfloat16
          mere.run model pull music-separate-mel-roformer-dereverb
          mere.run music separate ./room.wav --model music-separate-mel-roformer-dereverb
          mere.run music separate ./song.wav --output-dir ./song-stems --overlap 4
        """
    )

    @Argument(help: "Input audio file (WAV, MP3, M4A, FLAC, or another supported format).")
    var audio: String

    @Option(name: [.customShort("m"), .long], help: "Managed RoFormer or DeFormer model id.")
    var model: String = ModelResolver.ModelID.roFormerViperX1297.rawValue

    @Option(name: [.customLong("model-path")], help: "Explicit local root or checkpoint path for the selected model.")
    var modelPath: String?

    @Option(name: [.customShort("o"), .customLong("output-dir")], help: "Stem output directory. Defaults beside the input.")
    var outputDirectory: String?

    @Option(name: [.long], help: "Chunk overlap count. Defaults to the selected model's published value.")
    var overlap: Int?

    @Option(name: [.long], help: "Model compute type: float16, float32, or bfloat16 (DeFormer).")
    var dtype: String = "float16"

    @Flag(name: [.short, .long], help: "Suppress progress diagnostics on stderr.")
    var quiet: Bool = false

    func validate() throws {
        let selection: MusicSeparationSelection
        do {
            selection = try MusicSeparationSelection.resolve(modelID: model)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        let chunkSize = try selection.chunkSize()
        let resolvedOverlap = try overlap ?? selection.defaultOverlap()
        guard resolvedOverlap > 0, chunkSize.isMultiple(of: resolvedOverlap) else {
            throw ValidationError(
                "--overlap must be a positive divisor of \(chunkSize)"
            )
        }
        let normalizedDType = dtype.lowercased()
        guard selection.supportedDTypes.contains(normalizedDType) else {
            let allowed = selection.supportedDTypes.joined(separator: ", ")
            throw ValidationError("--dtype must be one of \(allowed)")
        }
    }

    func run() throws {
        try MLXBundleSupport.ensureAvailable(quiet: quiet)
        let inputURL = Self.userURL(audio)
        guard FileManager.default.fileExists(atPath: inputURL.path) else {
            throw ValidationError("Input audio file not found: \(inputURL.path)")
        }
        let selection = try MusicSeparationSelection.resolve(modelID: model)
        let resolvedOverlap = try overlap ?? selection.defaultOverlap()
        let modelRoot = try resolveModelRoot(selection: selection)
        let outputRoot = outputDirectory.map(Self.userURL)
            ?? Self.defaultOutputDirectory(for: inputURL)
        try FileManager.default.createDirectory(
            at: outputRoot,
            withIntermediateDirectories: true
        )

        if !quiet {
            CLIStderr.write("Decoding \(inputURL.path) at 44.1 kHz stereo\n")
        }
        let decoded = try MediaAudioIO.decode(
            inputURL,
            targetSampleRate: 44_100,
            channels: 2
        )
        let computeType: DType = switch dtype.lowercased() {
        case "float32": .float32
        case "bfloat16": .bfloat16
        default: .float16
        }
        if !quiet {
            CLIStderr.write("Loading \(selection.modelID) from \(modelRoot.path)\n")
        }
        let progressLabel = selection.progressLabel
        let progress: @Sendable (Int, Int) -> Void = { completed, total in
            if !quiet {
                CLIStderr.write("\(progressLabel) chunks: \(completed)/\(total)\n")
            }
        }
        let result: RoFormerSeparationResult
        let weightsSHA256: String
        switch selection {
        case .bandSplit(let profile):
            let separator = try RoFormerSeparator.load(
                resources: RoFormerResources(rootURL: modelRoot, profile: profile),
                dtype: computeType
            )
            result = try separator.separate(
                interleavedSamples: decoded.samples,
                sampleRate: 44_100,
                channels: 2,
                overlap: resolvedOverlap,
                progress: progress
            )
            weightsSHA256 = selection.weightsPin.sha256
        case .melBand(let profile):
            let separator = try MelBandRoFormerSeparator.load(
                resources: MelBandRoFormerResources(rootURL: modelRoot, profile: profile),
                dtype: computeType
            )
            result = try separator.separate(
                interleavedSamples: decoded.samples,
                sampleRate: 44_100,
                channels: 2,
                overlap: resolvedOverlap,
                progress: progress
            )
            weightsSHA256 = selection.weightsPin.sha256
        case .deformer(let profile):
            let checkpoint: DeFormerCheckpoint
            if modelPath != nil, !modelRoot.hasDirectoryPath, modelRoot.pathExtension == "pt" {
                checkpoint = try DeFormerResources.resolveLocalCheckpoint(at: modelRoot)
            } else {
                let resources = DeFormerResources(rootURL: modelRoot, profile: profile)
                if let pinned = try? resources.resolve() {
                    checkpoint = pinned
                } else if modelPath != nil {
                    checkpoint = try DeFormerResources.resolveLocalCheckpoint(at: modelRoot)
                } else {
                    checkpoint = try resources.resolve()
                }
            }
            let separator = try DeFormerSeparator.load(checkpoint: checkpoint, dtype: computeType)
            result = try separator.separate(
                interleavedSamples: decoded.samples,
                sampleRate: 44_100,
                channels: 2,
                overlapCount: resolvedOverlap,
                progress: progress
            )
            weightsSHA256 = checkpoint.weightsSHA256Verified
                ? selection.weightsPin.sha256
                : try ModelArtifactPin.fileSHA256(checkpoint.weightsURL)
        }

        let stemArtifacts = try result.stems.map { stem in
            let outputURL = outputRoot.appendingPathComponent("\(stem.name).wav")
            try MediaAudioIO.writeFloatWAV(
                samples: stem.samples,
                sampleRate: result.sampleRate,
                channels: result.channels,
                to: outputURL
            )
            return MusicSeparationManifest.Stem(
                name: stem.name,
                path: outputURL.path,
                sha256: try ModelArtifactPin.fileSHA256(outputURL)
            )
        }

        let manifestURL = outputRoot.appendingPathComponent("separation.json")
        let manifest = MusicSeparationManifest(
            schemaVersion: 1,
            createdAt: ISO8601DateFormatter().string(from: Date()),
            source: .init(
                path: inputURL.path,
                sha256: try ModelArtifactPin.fileSHA256(inputURL),
                sampleRate: result.sampleRate,
                channels: result.channels,
                frames: result.frameCount
            ),
            model: .init(
                id: selection.modelID,
                repository: selection.repository,
                revision: selection.revision,
                license: selection.license,
                weightsSHA256: weightsSHA256,
                computeType: dtype.lowercased()
            ),
            chunkSize: try selection.chunkSize(),
            overlap: resolvedOverlap,
            chunks: result.chunkCount,
            elapsedSeconds: result.elapsedSeconds,
            stems: stemArtifacts,
            manifestPath: manifestURL.path
        )
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        var manifestData = try encoder.encode(manifest)
        manifestData.append(0x0A)
        try manifestData.write(to: manifestURL, options: .atomic)
        var printed = try encoder.encode(GateWarned(manifest))
        printed.append(0x0A)
        try FileHandle.standardOutput.write(contentsOf: printed)

        if !quiet {
            CLIStderr.write("Saved \(result.stems.count) stems and manifest to \(outputRoot.path)\n")
        }
    }

    private func resolveModelRoot(selection: MusicSeparationSelection) throws -> URL {
        if let modelPath { return Self.userURL(modelPath) }
        return try ModelResolver().resolve(selection.resolverID).rootURL
    }

    private static func defaultOutputDirectory(for input: URL) -> URL {
        input.deletingLastPathComponent().appendingPathComponent(
            input.deletingPathExtension().lastPathComponent + "-stems",
            isDirectory: true
        )
    }

    private static func userURL(_ value: String) -> URL {
        URL(fileURLWithPath: NSString(string: value).expandingTildeInPath).standardizedFileURL
    }
}
