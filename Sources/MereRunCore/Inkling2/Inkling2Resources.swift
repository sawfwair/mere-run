import Foundation
import MereRunContract
import MereRunInkling2Model

public enum Inkling2Resources {
    public static let modelID = "vision-chat-inkling-2-small"
    public static let repository = "thinkingmachines/Inkling-2-Small"
    public static let revision = "aac974122acd33ddb0d3e1f54433a9c5dd2249ce"
    public static let miniModelID = ManagedModelID.inkling2Mini.rawValue
    public static let miniRepository = "Sawfwair/Inkling-2-Mini-Speed"
    public static let miniRevision = "54db8d3e8137dd2a7c890df7d4c1d2f862942860"
    public static let miniBaseModelID = ManagedModelID.inkling2MiniBase.rawValue
    public static let miniBaseRepository = "thinkingmachines/Inkling-2-Mini-Base"
    public static let miniBaseRevision = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
    public static let miniBaseMaximumContextLength = 524_288
    public static let miniOfficialModelID = ManagedModelID.inkling2MiniOfficial.rawValue
    public static let miniOfficialRepository = "thinkingmachines/Inkling-2-Mini"
    public static let miniOfficialRevision = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
    public static let miniQ8HeadModelID = ManagedModelID.inkling2MiniQ8Head.rawValue
    public static let miniQ8HeadRepository = "Sawfwair/Inkling-2-Mini-Q8-Head"
    public static let miniQ8HeadRevision = "6e2909a5ed4956cec636e6517d365676086f90df"
    public static let defaultContextLength = 8_192
    public static let maximumContextLength = 1_048_576
    public static let snapshotPatterns = ["config.json", "hf_quant_config.json", "processor_config.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
        "model.safetensors.index.json", "model-*.safetensors", "README.md", "LICENSE*"]
    static let miniBaseSnapshotPatterns = snapshotPatterns.filter { $0 != "chat_template.jinja" } + [
        "generation_config.json", "tiktoken/tokenizer.model"
    ]
    static let miniSnapshotPatterns = snapshotPatterns + ["mtp.safetensors"]
    static let miniQ8HeadSnapshotPatterns = miniSnapshotPatterns + [
        "generation_config.json", "tiktoken/tokenizer.model", "UPSTREAM_README.md"
    ]
    static let speedDraftFiles = [
        Inkling2Weights.speedDraftHeadDirectory, Inkling2Weights.speedDraftFoldDirectory
    ].flatMap { directory in
        ["config.json", "head.safetensors", "model.safetensors.index.json"].map { "\(directory)/\($0)" }
    }
    static let miniSpeedSnapshotPatterns = miniQ8HeadSnapshotPatterns + speedDraftFiles + [
        "SHA256SUMS", "DRAFT_SHA256SUMS", "UPSTREAM_MTPLX_SPEED.md", "UPSTREAM_MTPLX_BARE.md"
    ]
    private static let miniModels = [
        miniModelID, miniRepository, miniQ8HeadModelID, miniQ8HeadRepository, miniOfficialModelID, miniOfficialRepository
    ]

    public static func handles(modelSpec: String) -> Bool {
        family(for: modelSpec) != nil
    }

    static func family(for modelSpec: String) -> MereRunCapabilityCatalog.TextChatFamily? {
        func matches(_ names: [String]) -> Bool {
            names.contains { $0.caseInsensitiveCompare(modelSpec) == .orderedSame }
        }
        if matches([miniBaseModelID, miniBaseRepository]) { return .inkling2MiniBase }
        if matches(miniModels) { return .inkling2Mini }
        if matches([modelID, repository, repository + "-MXFP8"]) { return .inkling2 }
        return localCheckpoint(for: modelSpec)?.family
    }

    // Mini Base ends on <|endoftext|>. Chat Mini uses <|content_model_end_sampling|>.
    // A missing chat template alone must never turn a damaged chat install into a base model.
    static func isMiniBase(modelType: String, eosTokenID: Int?) -> Bool {
        Inkling2Configuration.isMiniBase(modelType: modelType, eosTokenID: eosTokenID)
    }

    public static func localModelRoot(for modelSpec: String) -> String? {
        localCheckpoint(for: modelSpec)?.root.path
    }

    private static func localCheckpoint(for modelSpec: String) -> (root: URL, family: MereRunCapabilityCatalog.TextChatFamily)? {
        struct Envelope: Decodable {
            let model_type: String
            let eos_token_id: Int?
        }
        let root = URL(fileURLWithPath: (modelSpec as NSString).expandingTildeInPath).standardizedFileURL
        guard let data = try? Data(contentsOf: root.appendingPathComponent("config.json")),
              let config = try? JSONDecoder().decode(Envelope.self, from: data) else { return nil }
        if config.model_type == "inkling2" { return (root, .inkling2) }
        guard config.model_type == "inkling2_loop" else { return nil }
        let base = isMiniBase(modelType: config.model_type, eosTokenID: config.eos_token_id)
        return (root, base ? .inkling2MiniBase : .inkling2Mini)
    }

    static func missingFiles(
        root: URL, isBase: Bool = false, requiresDraft: Bool, requiresSpeedDraft: Bool = false, fileManager: FileManager
    ) -> [URL] {
        var metadata = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"]
        if !isBase { metadata.append("chat_template.jinja") }
        if requiresDraft { metadata.append("mtp.safetensors") }
        if requiresSpeedDraft { metadata += speedDraftFiles }
        var missing = metadata.map { root.appendingPathComponent($0) }.filter { !fileManager.fileExists(atPath: $0.path) }
        if isBase, localCheckpoint(for: root.path)?.family != .inkling2MiniBase,
           !missing.contains(root.appendingPathComponent("config.json")) {
            missing.append(root.appendingPathComponent("config.json"))
        }
        let indexURL = root.appendingPathComponent("model.safetensors.index.json")
        if let data = try? Data(contentsOf: indexURL), let index = try? JSONDecoder().decode(HFSafetensorsIndex.self, from: data),
           !index.shardFilenames.isEmpty,
           index.shardFilenames.allSatisfy({ $0 == URL(fileURLWithPath: $0).lastPathComponent && $0.hasSuffix(".safetensors") }) {
            missing += index.shardFilenames.map { root.appendingPathComponent($0) }.filter { !fileManager.fileExists(atPath: $0.path) }
        } else if !missing.contains(indexURL) { missing.append(indexURL) }
        return missing
    }
}
