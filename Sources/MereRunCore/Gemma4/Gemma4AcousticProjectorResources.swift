import Foundation

public struct Gemma4AcousticProjectorResources: Sendable, Hashable {
    public static let modelId = ManagedModelID.gemma4TurboAcousticProjector.rawValue
    public static let upstreamRepoId = "Sawfwair/Gemma-4-26B-A4B-Acoustic-Prefix-Projector-v2"
    public static let upstreamRevision = "cac966d7c7cb7a084ac77d68254e6aa93b4bcfb7"
    public static let estimatedDownloadBytes: Int64 = 26_068_335
    public static let snapshotPatterns = [
        "config.json",
        "model.safetensors",
        "README.md",
    ]

    public var rootURL: URL

    public init(rootURL: URL) {
        self.rootURL = rootURL
    }

    public var configURL: URL { rootURL.appending(path: "config.json") }
    public var weightsURL: URL { rootURL.appending(path: "model.safetensors") }

    public func validate(fileManager: FileManager = .default) -> [URL] {
        var missing: [URL] = []
        if !fileManager.fileExists(atPath: configURL.path) {
            missing.append(configURL)
        }
        if !fileManager.fileExists(atPath: weightsURL.path) {
            missing.append(weightsURL)
        }
        return missing
    }
}
