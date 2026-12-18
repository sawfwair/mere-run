import Foundation

public enum DeFormerModelProfile: String, CaseIterable, Sendable {
    case small
    case medium
    case paper
    case paperAdv

    public static func resolve(modelID: String) throws -> Self {
        guard let profile = allCases.first(where: { $0.modelID == modelID }) else {
            throw DeFormerError.invalidConfiguration("unsupported DeFormer model id \(modelID)")
        }
        return profile
    }

    public var modelID: String {
        switch self {
        case .small:
            ModelResolver.ModelID.deformerSmall.rawValue
        case .medium:
            ModelResolver.ModelID.deformerMedium.rawValue
        case .paper:
            ModelResolver.ModelID.deformerPaper.rawValue
        case .paperAdv:
            ModelResolver.ModelID.deformerPaperAdv.rawValue
        }
    }

    public var checkpointFilename: String {
        switch self {
        case .small: "deformer_s.pt"
        case .medium: "deformer_m.pt"
        case .paper: "deformer_paper.pt"
        case .paperAdv: "deformer_paper_adv.pt"
        }
    }

    public var configuration: DeFormerConfiguration {
        switch self {
        case .small:
            DeFormerConfiguration(
                dims: [4, 256, 512],
                slotWidth: 512,
                numDeMixLayers: 6
            )
        case .medium:
            DeFormerConfiguration(
                dims: [4, 256, 768],
                slotWidth: 768,
                numDeMixLayers: 12
            )
        case .paper, .paperAdv:
            DeFormerConfiguration(
                dims: [4, 240, 480, 960],
                slotWidth: 896,
                numDeMixLayers: 6
            )
        }
    }

    package var expectedTensorCount: Int {
        switch self {
        case .small: 385
        case .medium: 517
        case .paper, .paperAdv: 475
        }
    }

    package var expectedScalarCount: Int {
        switch self {
        case .small: 46_009_488
        case .medium: 152_484_752
        case .paper, .paperAdv: 155_789_552
        }
    }

    public var weightsPin: ModelArtifactPin {
        switch self {
        case .small:
            ModelArtifactPin(
                filename: "deformer_s.pt",
                byteCount: 184_163_829,
                sha256: "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718"
            )
        case .medium:
            ModelArtifactPin(
                filename: "deformer_m.pt",
                byteCount: 610_106_807,
                sha256: "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae"
            )
        case .paper:
            ModelArtifactPin(
                filename: "deformer_paper.pt",
                byteCount: 623_316_505,
                sha256: "817259d48fdd71925e966dde29cfc5a0f018b7733fe054d60080de37d0ad8b81"
            )
        case .paperAdv:
            ModelArtifactPin(
                filename: "deformer_paper_adv.pt",
                byteCount: 623_319_872,
                sha256: "5e7c18ff9bf9c1b5e515fb752f804f79cd1b717744fa0323ab06a58f7609ae98"
            )
        }
    }

    public var estimatedDownloadBytes: Int64 {
        Int64(weightsPin.byteCount
            + DeFormerResources.licensePin.byteCount
            + DeFormerResources.readmePin.byteCount
            + DeFormerResources.checksumsPin.byteCount)
    }

    var pins: [ModelArtifactPin] {
        [
            weightsPin,
            DeFormerResources.licensePin,
            DeFormerResources.readmePin,
            DeFormerResources.checksumsPin,
        ]
    }
}

public struct DeFormerCheckpoint: Sendable {
    public let profile: DeFormerModelProfile?
    public let rootURL: URL
    public let weightsURL: URL
    public let licenseURL: URL?
    public let readmeURL: URL?
    public let configuration: DeFormerConfiguration
    public let weightsSHA256Verified: Bool

    public init(
        profile: DeFormerModelProfile?,
        rootURL: URL,
        weightsURL: URL,
        licenseURL: URL?,
        readmeURL: URL?,
        configuration: DeFormerConfiguration,
        weightsSHA256Verified: Bool
    ) {
        self.profile = profile
        self.rootURL = rootURL
        self.weightsURL = weightsURL
        self.licenseURL = licenseURL
        self.readmeURL = readmeURL
        self.configuration = configuration
        self.weightsSHA256Verified = weightsSHA256Verified
    }
}

public struct DeFormerResources: Sendable {
    public static let repository = "facebook/DeFormer"
    public static let revision = "5e8783ca563f997dc697bc10c0241a1e42d63ee7"
    public static let license = "CC-BY-NC-4.0"

    public static let licensePin = ModelArtifactPin(
        filename: "LICENSE",
        byteCount: 19_337,
        sha256: "1b0556efdc7e72b17b706c041002c6cdc1e0aa257f5e5676ea0f887b2f0854ec"
    )
    public static let readmePin = ModelArtifactPin(
        filename: "README.md",
        byteCount: 6_207,
        sha256: "e24fccb8accdc770e4dd2ef8b1c0b0d18684d95fc970cbab17ae1f90132ba532"
    )
    public static let checksumsPin = ModelArtifactPin(
        filename: "checksums.sha256",
        byteCount: 332,
        sha256: "87b637147aa535291eb8fbb35412365afcfa01533ee0d184c66f3c13e5204c64"
    )

    public let rootURL: URL
    public let profile: DeFormerModelProfile

    public init(rootURL: URL, profile: DeFormerModelProfile = .medium) {
        self.rootURL = rootURL.standardizedFileURL
        self.profile = profile
    }

    public init(rootURL: URL, modelID: String) throws {
        self.init(rootURL: rootURL, profile: try DeFormerModelProfile.resolve(modelID: modelID))
    }

    public static func configuration(for profile: DeFormerModelProfile) -> DeFormerConfiguration {
        profile.configuration
    }

    public func validate(fileManager: FileManager = .default) -> [URL] {
        profile.pins.compactMap { pin in
            do {
                _ = try pin.verify(in: rootURL, fileManager: fileManager)
                return nil
            } catch {
                return rootURL.appendingPathComponent(pin.filename)
            }
        }
    }

    public func validationMessages(fileManager: FileManager = .default) -> [String] {
        profile.pins.compactMap { pin in
            do {
                _ = try pin.verify(in: rootURL, fileManager: fileManager)
                return nil
            } catch {
                return error.localizedDescription
            }
        }
    }

    public func resolve() throws -> DeFormerCheckpoint {
        let weightsURL = try profile.weightsPin.verify(in: rootURL)
        let licenseURL = try Self.licensePin.verify(in: rootURL)
        let readmeURL = try Self.readmePin.verify(in: rootURL)
        _ = try Self.checksumsPin.verify(in: rootURL)
        let configuration = profile.configuration
        try configuration.validate()
        return DeFormerCheckpoint(
            profile: profile,
            rootURL: rootURL,
            weightsURL: weightsURL,
            licenseURL: licenseURL,
            readmeURL: readmeURL,
            configuration: configuration,
            weightsSHA256Verified: true
        )
    }

    public static func resolveLocalCheckpoint(at pathURL: URL) throws -> DeFormerCheckpoint {
        let standardized = pathURL.standardizedFileURL
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: standardized.path, isDirectory: &isDirectory) else {
            throw DeFormerError.invalidConfiguration("checkpoint path not found: \(standardized.path)")
        }
        let weightsURL: URL
        let rootURL: URL
        if isDirectory.boolValue {
            rootURL = standardized
            guard let found = DeFormerModelProfile.allCases
                .map({ standardized.appendingPathComponent($0.checkpointFilename) })
                .first(where: { FileManager.default.fileExists(atPath: $0.path) })
            else {
                throw DeFormerError.invalidConfiguration(
                    "no DeFormer .pt checkpoint found in \(standardized.path)"
                )
            }
            weightsURL = found
        } else {
            weightsURL = standardized
            rootURL = standardized.deletingLastPathComponent()
        }
        let archive = try PyTorchStateDictArchive(url: weightsURL)
        if let version = archive.formatVersion, version > 1 {
            throw DeFormerError.unsupportedCheckpointFormatVersion(version)
        }
        guard let configuration = try archive.decodeConfig(DeFormerConfiguration.self) else {
            throw DeFormerError.missingCheckpointConfiguration
        }
        try configuration.validate()
        let matchedProfile = DeFormerModelProfile.allCases.first {
            $0.checkpointFilename == weightsURL.lastPathComponent && $0.configuration == configuration
        }
        return DeFormerCheckpoint(
            profile: matchedProfile,
            rootURL: rootURL,
            weightsURL: weightsURL,
            licenseURL: nil,
            readmeURL: nil,
            configuration: configuration,
            weightsSHA256Verified: false
        )
    }
}
