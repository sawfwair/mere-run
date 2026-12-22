import Foundation

/// Each released student has its own sampling recipe and EMA snapshot.
/// The generator archive already contains LiTo's voxel and Gaussian heads.
public enum FLiToVariant: String, Sendable, Codable, CaseIterable {
    case oneStep = "flito_1step"
    case fourStepMF = "flito_4step_mfinit"
    case fourStepDMD = "flito_4step_dmdinit"

    public var modelID: String {
        switch self {
        case .oneStep: ModelResolver.ModelID.image3DFLiTo1Step.rawValue
        case .fourStepMF: ModelResolver.ModelID.image3DFLiTo4StepMF.rawValue
        case .fourStepDMD: ModelResolver.ModelID.image3DFLiTo4StepDMD.rawValue
        }
    }

    public init?(modelID: String) {
        guard let variant = Self.allCases.first(where: { $0.modelID == modelID }) else { return nil }
        self = variant
    }

    public var steps: Int { self == .oneStep ? 1 : 4 }

    public var generator: ModelArtifactPin {
        let filename = "\(rawValue).ckpt"
        switch self {
        case .oneStep:
            return .init(filename: filename, byteCount: 4_061_199_807,
                         sha256: "c60b0d0f33de5add2bd1e2e8c1ce5235b118c73766671aca38c73d9409415492")
        case .fourStepMF:
            return .init(filename: filename, byteCount: 4_061_210_553,
                         sha256: "fcc374ff3f55bb780f75cdb929c6c322a6dc17b7f917564bed83ea4c4a7c1cc9")
        case .fourStepDMD:
            return .init(filename: filename, byteCount: 3_609_667_257,
                         sha256: "d5359745a08e3a99de3332aa7ca1a1dbde35d9bdbf15e214241f989637797f81")
        }
    }

    public var artifacts: [ModelArtifactPin] {
        [generator, FLiToResources.license, FLiToResources.dino, Trellis2Resources.structureDecoderPin]
    }
}

public enum FLiToResources {
    public static let repository = "apple/FLiTo"
    public static let revision = "b84cb6fe868b9724c27b9c832dccd743c9af7d9a"
    public static let referenceRevision = "8eb704e8fc34c09b86e939cfe105ced95a1cb78c"
    public static let dinoRepository = "facebook/dinov2-with-registers-large"
    public static let dinoRevision = "e4c89a4e05589de9b3e188688a303d0f3c04d0f3"
    public static let defaultModelID = FLiToVariant.oneStep.modelID
    static let license = ModelArtifactPin(
        filename: "LICENSE", byteCount: 5_815,
        sha256: "343c50837f76e2536440b8fd0faf5038cf75e883b49334b79a2f826f55510c5b"
    )
    static let dino = ModelArtifactPin(
        filename: "dependencies/dinov2/model.safetensors", byteCount: 1_217_539_376,
        sha256: "edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b"
    )

    /// Local roots may contain several students. In that case select a file
    /// explicitly so the sampling recipe is never guessed from a tensor shape.
    public static func resolve(requestedModel: String? = nil) async throws -> FLiToCheckpoint {
        let requested = requestedModel?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let name = requested.isEmpty ? defaultModelID : requested
        if let spec = ManagedModelCatalog.spec(for: name), let variant = FLiToVariant(modelID: spec.id) {
            let result = try await ManagedModelResolver.resolveForRuntime(
                requestedModel: variant.modelID, defaultModelID: defaultModelID, allowAutoDownload: false
            )
            // Managed resolution has already verified the complete pinned root.
            if result.source == .managedStore {
                return FLiToCheckpoint(verifiedRoot: result.url, variant: variant)
            }
            return try verified(root: result.url, variant: variant)
        }

        let url = URL(fileURLWithPath: name).standardizedFileURL
        var directory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &directory) else {
            throw FLiToResourceError.unknownModel(name)
        }
        let root = directory.boolValue ? url : url.deletingLastPathComponent()
        let variants = FLiToVariant.allCases.filter { variant in
            let file = root.appendingPathComponent(variant.generator.filename)
            return directory.boolValue ? FileManager.default.fileExists(atPath: file.path) : file == url
        }
        guard variants.count == 1, let variant = variants.first else {
            throw FLiToResourceError.ambiguousCheckpoint(name)
        }
        return try verified(root: root, variant: variant)
    }

    private static func verified(root: URL, variant: FLiToVariant) throws -> FLiToCheckpoint {
        for pin in variant.artifacts {
            try Task.checkCancellation()
            _ = try pin.verify(in: root)
        }
        return FLiToCheckpoint(verifiedRoot: root, variant: variant)
    }
}

public struct FLiToCheckpoint: Sendable {
    public let root: URL
    public let variant: FLiToVariant
    public var generatorURL: URL { root.appendingPathComponent(variant.generator.filename) }
    public var dinoURL: URL { root.appendingPathComponent(FLiToResources.dino.filename) }
    public var structureURL: URL { root.appendingPathComponent(Trellis2Resources.structureDecoderPin.filename) }

    init(verifiedRoot: URL, variant: FLiToVariant) {
        self.root = verifiedRoot
        self.variant = variant
    }
}

enum FLiToResourceError: LocalizedError {
    case unknownModel(String)
    case ambiguousCheckpoint(String)

    var errorDescription: String? {
        switch self {
        case .unknownModel(let name):
            "Expected a managed FLiTo model or a local FLiTo checkpoint directory. Could not resolve '\(name)'."
        case .ambiguousCheckpoint(let name):
            "Select exactly one released FLiTo generator .ckpt file in '\(name)' with --model."
        }
    }
}
