import Foundation
import MereRunContract
import MereRunLFM3Model

public struct LFM3Resources: Sendable {
    public static let text = LFM3Resources(
        id: ModelResolver.ModelID.lfm3TextQAD4Bit.rawValue, variant: .text,
        revision: "f72dfe953f534820b0cbbbff63b003fd2d43ced5",
        targetRevision: "cd0c74c575b5c416f3011b5b4c298077f26ca8c2",
        draftRevision: "d061c25fbbc1c516a1e0ff077e0195bf860d2277",
        bytes: 1_299_519_827
    )
    public static let vision = LFM3Resources(
        id: ModelResolver.ModelID.lfm3VisionQAD4Bit.rawValue, variant: .vision,
        revision: "f0d0e1df7bbbfad5bee7ea013f07ab1e9045645e",
        targetRevision: "1add221a5ea6c047fcf1eaaf2d247939d7cf8849",
        draftRevision: "029d22bdaef815fd6ec44e9a6b01521b947a1729",
        bytes: 1_678_518_741
    )

    public let id: String
    let variant: LFM3Variant
    let revision, targetRevision, draftRevision: String
    let bytes: Int64

    public var contextLength: Int { variant.contextLength }

    public var installationHint: String {
        "After reviewing the LFM license, run 'mere.run model pull \(id) --accept-model-license'."
    }

    public var repository: String { "LiquidAI/\(variant.rawValue)" }
    var family: MereRunCapabilityCatalog.TextChatFamily { variant == .text ? .lfm3 : .lfm3VL }

    private static func local(_ model: String) -> (path: String, resources: Self)? {
        guard model.hasPrefix("/") || model.hasPrefix(".") || model.hasPrefix("~") else { return nil }
        let url = URL(fileURLWithPath: (model as NSString).expandingTildeInPath).standardizedFileURL
        guard let data = try? Data(contentsOf: url.appending(path: "config.json")),
              let type = try? JSONDecoder().decode(ModelType.self, from: data).type,
              type == "lfm3" || type == "lfm3_vl" else { return nil }
        return (url.path, type == "lfm3" ? text : vision)
    }

    public static func localModelRoot(for model: String) -> String? {
        local(model)?.path
    }

    private struct ModelType: Decodable {
        let type: String
        enum CodingKeys: String, CodingKey { case type = "model_type" }
    }

    public static func matching(_ model: String) -> Self? {
        if let found = [text, vision].first(where: {
            $0.id == model.lowercased() || $0.repository.caseInsensitiveCompare(model) == .orderedSame
        }) { return found }
        return local(model)?.resources
    }

    private var metadata: HubFallbackConfig {
        let files = ["LICENSE", "config.json", "tokenizer.json", "tokenizer_config.json",
                     "generation_config.json", "chat_template.jinja"]
        return .init(repoId: repository, revision: revision,
                     patterns: files + (variant == .vision ? ["processor_config.json"] : []))
    }

    private var mounts: [MountedHubFallbackConfig] {
        let targets = ["LICENSE", variant.targetFile] + (variant == .vision ? [LFM3Variant.projectorFile] : [])
        return [
            .init(destinationPath: "target", hubFallback: .init(
                repoId: repository + "-GGUF", revision: targetRevision, patterns: targets
            )),
            .init(destinationPath: "dflash2", hubFallback: .init(
                repoId: repository + "-DFlash2-GGUF", revision: draftRevision, patterns: ["LICENSE", variant.draftFile]
            )),
        ]
    }

    private var restriction: ManagedModelUsageRestriction {
        let summary = "LiquidAI's LFM Open License v1.0 applies to the model and its DFlash2 drafter. Review the commercial use terms before use."
        let sources = [MountedHubFallbackConfig(destinationPath: "model", hubFallback: metadata)] + mounts
        return .init(summary: summary, terms: sources.map {
            let source = $0.hubFallback
            return .init(component: $0.destinationPath, license: "LFM Open License v1.0", summary: summary,
                         sourceRepoId: source.repoId, sourceRevision: source.revision,
                         licenseURL: "https://huggingface.co/\(source.repoId)/blob/\(source.revision)/LICENSE")
        })
    }

    var spec: ManagedModelSpec {
        let vision = variant == .vision
        return ManagedModelSpec(
            id: id, category: vision ? .visionChat : .textChat, installShape: .directoryRoot,
            hubFallback: metadata, mountedHubFallbacks: mounts,
            upstreamRepoId: repository, upstreamRevision: revision, usageRestriction: restriction,
            validationKind: .lfm3, runtimeAutoDownloadAllowed: false, estimatedDownloadBytes: bytes,
            defaultCLICommands: ["text chat", "api serve"], apiProfile: .lfm3(vision: vision),
            manifestTemplate: .init(
                engine: .lfm3, family: .liquid, tier: .nano, variant: .standard, precision: .int4,
                quantization: .init(bits: 4, groupSize: 32, scheme: "gguf-q4_0"),
                supports: vision ? [.chat, .visionChat] : [.chat]
            ),
            capability: .init(
                "\(variant.rawValue) QAD 4-bit",
                "LiquidAI \(vision ? "vision and text" : "text") chat with native DFlash2 tree verification.",
                minimum: 8, recommended: vision ? 16 : 8, setup: true
            )
        )
    }

    func missingPaths(in root: URL, fileManager: FileManager) -> [URL] {
        let files = metadata.patterns + mounts.flatMap { mount in
            mount.hubFallback.patterns.map { "\(mount.destinationPath)/\($0)" }
        }
        let missing = files.filter {
            var directory: ObjCBool = false
            return !fileManager.fileExists(atPath: root.appending(path: $0).path, isDirectory: &directory)
                || directory.boolValue
        }
        return missing.map { root.appending(path: $0) }
    }

    public func validationMessages(in root: URL, fileManager: FileManager = .default) -> [String] {
        let missing = missingPaths(in: root, fileManager: fileManager)
        if !missing.isEmpty { return missing.map { "Missing \(variant.rawValue) file: \($0.path)." } }
        do {
            try variant.validateBundle(at: root)
            return []
        } catch {
            return ["Invalid \(variant.rawValue) bundle: \(error.localizedDescription)"]
        }
    }
}
