import Foundation
import MereRunNemoChonkModel

public enum NemoChonkResources {
    public static let modelID = "vision-chat-nemochonk-nano-95b-a7b"
    public static let repository = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    public static let revision = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
    public static let maximumContextLength = 1_048_576
    public static let recommendedTemperature = 1.0
    public static let recommendedTopP = 1.0
    public static let recommendedMinP = 0.005
    static let required = ["params.json", "tekken.json", "consolidated.safetensors.index.json"] + NemoChonkCheckpoint.shards
    static let snapshotPatterns = required + ["LICENSE.md", "README.md"]

    public static func handles(modelSpec: String) -> Bool {
        [modelID, repository].contains { $0.caseInsensitiveCompare(modelSpec) == .orderedSame }
            || localModelRoot(for: modelSpec) != nil
    }

    public static func localModelRoot(for spec: String) -> String? {
        let root = URL(fileURLWithPath: spec).standardizedFileURL
        guard (try? NemoChonkCheckpoint.validateParameters(root: root)) != nil else { return nil }
        return root.path
    }

    static func validate(root: URL) throws {
        try NemoChonkCheckpoint.validate(root: root)
        _ = try NemoChonkTokenizer(root: root)
    }

    static func missingFiles(root: URL, fileManager: FileManager) -> [URL] {
        required.map { root.appendingPathComponent($0) }.filter { !fileManager.fileExists(atPath: $0.path) }
    }
}
