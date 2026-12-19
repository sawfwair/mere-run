import Foundation

public enum DialogDCNResources {
    public static let repository = "typealias/Dialog-DCN-1-1.7B-CoreML"
    public static let revision = "1b81388b753498529701184bf427c0e9aaa6c1bb"
    public static let faithfulModelID = ManagedModelID.dialogDCN17B.rawValue
    public static let imperceptibleModelID = ManagedModelID.dialogDCN17BSmall.rawValue

    public static func variantName(for modelID: String) -> String {
        modelID == imperceptibleModelID ? "imperceptible" : "faithful"
    }

    public static func requiredFiles(variant: String) -> [String] {
        var files = [
            "embed_f16.npy",
            "head_f16.npy",
            "mel_filters.npy",
            "tokenizer.json",
            "\(variant)/meta.json",
            "\(variant)/audio.mlmodelc/coremldata.bin",
            "\(variant)/audio.mlmodelc/weights/weight.bin",
        ]
        for chunk in 0..<4 {
            files.append("\(variant)/lm\(chunk).mlmodelc/coremldata.bin")
            files.append("\(variant)/lm\(chunk).mlmodelc/weights/weight.bin")
        }
        return files
    }

    public static func downloadPatterns(variant: String) -> [String] {
        [
            "\(variant)/**",
            "embed_f16.npy",
            "head_f16.npy",
            "mel_filters.npy",
            "tokenizer.json",
            "LICENSE",
            "LICENSE-Qwen3-ASR",
            "NOTICE",
            "README.md",
        ]
    }

    public static func isLocalCheckpoint(_ root: URL, fileManager: FileManager = .default) -> Bool {
        let hasShared = fileManager.fileExists(atPath: root.appendingPathComponent("embed_f16.npy").path)
            && fileManager.fileExists(atPath: root.appendingPathComponent("head_f16.npy").path)
            && fileManager.fileExists(atPath: root.appendingPathComponent("mel_filters.npy").path)
            && fileManager.fileExists(atPath: root.appendingPathComponent("tokenizer.json").path)
        guard hasShared else { return false }
        return fileManager.fileExists(atPath: root.appendingPathComponent("faithful/meta.json").path)
            || fileManager.fileExists(atPath: root.appendingPathComponent("imperceptible/meta.json").path)
    }

    public static func detectedVariant(in root: URL, preferred: String? = nil, fileManager: FileManager = .default) -> String {
        if let preferred,
           fileManager.fileExists(atPath: root.appendingPathComponent("\(preferred)/meta.json").path) {
            return preferred
        }
        if fileManager.fileExists(atPath: root.appendingPathComponent("faithful/meta.json").path) {
            return "faithful"
        }
        return "imperceptible"
    }

    static func spec(imperceptible: Bool) -> ManagedModelSpec {
        let id: ManagedModelID = imperceptible ? .dialogDCN17BSmall : .dialogDCN17B
        let variant = imperceptible ? "imperceptible" : "faithful"
        return ManagedModelSpec(
            id: id.rawValue,
            category: .audio,
            installShape: .directoryRoot,
            hubFallback: .init(
                repoId: repository,
                revision: revision,
                patterns: downloadPatterns(variant: variant)
            ),
            upstreamRepoId: repository,
            upstreamRevision: revision,
            validationKind: imperceptible ? .dialogDCN17BSmall : .dialogDCN17B,
            runtimeAutoDownloadAllowed: false,
            estimatedDownloadBytes: imperceptible ? 2_200_000_000 : 2_700_000_000,
            defaultCLICommands: ["speech decide", "speech route"],
            apiAvailability: .cliOnly,
            manifestTemplate: .init(
                engine: .dialogDCNCoreML,
                family: .audio,
                tier: .base,
                variant: imperceptible ? .distilled : .standard,
                precision: .fp16,
                supports: [.turnDetection, .audioUnderstanding],
                components: .rootText
            ),
            capability: .init(
                imperceptible ? "Dialog-DCN-1 1.7B (Core ML Small)" : "Dialog-DCN-1 1.7B (Core ML)",
                imperceptible
                    ? "Compact Apple Neural Engine audio decision model for ~50 ms turn-taking, barge-in, bystander, and tone checks."
                    : "Apple Neural Engine audio decision model for ~50 ms turn-taking, barge-in, bystander, and tone checks with zero GPU contention.",
                minimum: 8,
                recommended: 16
            )
        )
    }
}
