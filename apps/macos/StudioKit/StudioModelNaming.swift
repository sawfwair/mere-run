import Foundation

/// How a model id reads to a person. One place, so the composer chip, the Converse thread
/// header, the inspector, the Models page, the Adapters page, the readiness card, and the
/// Activity popover all print the same name for the same id: the title the model inventory
/// reports when it is known, else a name formatted from the id. The exact id stays in tooltips
/// and in the Command view, so the friendly name never hides what the CLI actually expects.
package enum StudioModelNaming {
    /// The mode's template default, shown as "Auto".
    package static func defaultModelID(for mode: StudioMode) -> String {
        CommandCatalog.template(id: mode.defaultTemplateID)?.defaultModel ?? ""
    }

    /// The name for an inventory row: its own title, else the id formatted.
    package static func displayName(_ row: StudioModelInventoryRow) -> String {
        row.title ?? formattedName(row.id)
    }

    /// The model id a draft actually runs with: its explicit model, else the mode's template
    /// default. Empty only when the mode has no default at all.
    package static func resolvedModelID(for mode: StudioMode, model: String) -> String {
        let current = model.trimmingCharacters(in: .whitespacesAndNewlines)
        return current.isEmpty ? defaultModelID(for: mode) : current
    }

    /// What a picker shows for a draft: the resolved model's name, or "Auto" when the mode has
    /// no default.
    package static func displayLabel(for mode: StudioMode, model: String, titles: StudioModelTitles) -> String {
        let resolved = resolvedModelID(for: mode, model: model)
        return resolved.isEmpty ? "Auto" : displayName(resolved, titles: titles)
    }

    /// A human-facing label for a model id: the inventory's title when `titles` has one, else the
    /// id with its modality/category prefix dropped and the distinctive remainder title-cased,
    /// keeping the casing the model cards print ("text-agent-deepseek-v4-flash" → "Deepseek V4
    /// Flash", "text-chat-qwen3.6-4b" → "Qwen3.6 4B", "vision-chat-qwen3.6-vl-4b" → "Qwen3.6-VL
    /// 4B"). Callers pass the titles rather than reading a shared table, so a surface re-renders
    /// when the inventory it observes changes and a presenter stays a pure function.
    package static func displayName(_ id: String, titles: StudioModelTitles) -> String {
        titles[id] ?? formattedName(id)
    }

    private static func formattedName(_ id: String) -> String {
        let leaf = id.components(separatedBy: "/").last ?? id
        var core = leaf
        for prefix in categoryPrefixes where core.hasPrefix(prefix) {
            core = String(core.dropFirst(prefix.count))
            break
        }
        var words: [String] = []
        for token in core.split(separator: "-") {
            let word = capitalize(token)
            // A family qualifier hyphenates onto the name it qualifies, the way the model cards
            // print it: "qwen3.6-vl-4b" is "Qwen3.6-VL 4B", not "Qwen3.6 VL 4B".
            if hyphenatedQualifiers.contains(token.lowercased()), let previous = words.popLast() {
                words.append("\(previous)-\(word)")
            } else {
                words.append(word)
            }
        }
        let label = words.joined(separator: " ")
        return label.isEmpty ? leaf : label
    }

    /// The category prefixes `model list` ids carry, longest first so "speech-tts-" wins over
    /// "speech-".
    private static let categoryPrefixes = [
        "text-chat-", "text-agent-", "text-embed-", "text-code-", "text-decide-", "text-classify-",
        "image-3d-", "image-", "video-", "music-", "sfx-", "speech-tts-", "speech-asr-", "speech-",
        "embed-", "vision-ground-", "vision-segment-", "vision-chat-", "vision-ocr-", "vision-", "text-"
    ]

    /// Tokens whose printed casing is not title case: acronyms and product names the model cards
    /// spell a particular way. Everything else title-cases.
    private static let knownCasing: [String: String] = [
        "vl": "VL", "tdt": "TDT", "rt": "RT", "rt2": "RT2", "ltx": "LTX", "ltx2": "LTX-2",
        "mtp": "MTP", "lora": "LoRA", "asr": "ASR", "tts": "TTS", "ocr": "OCR", "vae": "VAE",
        "clip": "CLIP", "t5": "T5", "mmdit": "MMDiT", "dit": "DiT", "sdxl": "SDXL", "sam": "SAM",
        "3d": "3D", "hd": "HD", "sfx": "SFX", "ai": "AI", "gguf": "GGUF", "mlx": "MLX",
        "ace": "ACE", "q4": "Q4", "q8": "Q8", "fp8": "FP8", "bf16": "BF16", "int4": "INT4",
        "int8": "INT8", "triposr": "TripoSR", "trellis2": "TRELLIS.2", "instantmesh": "InstantMesh",
        "flito": "FLiTo", "1step": "1-step", "4step": "4-step", "mfinit": "(MF init)", "dmdinit": "(DMD init)",
        "flux2": "FLUX.2", "zimage": "Z-Image", "glm": "GLM", "nvfp4": "NVFP4", "4bit": "4-bit",
        "8bit": "8-bit", "voicedesign": "VoiceDesign", "customvoice": "CustomVoice", "optiq": "OptiQ",
        "gemma4": "Gemma 4", "e4b": "E4B", "qwen36": "Qwen3.6"
    ]

    /// Qualifiers that hyphenate onto the name they qualify, the way the model cards print them:
    /// "qwen3.6-vl-4b" is "Qwen3.6-VL 4B", while "parakeet-tdt" stays "Parakeet TDT".
    private static let hyphenatedQualifiers: Set<String> = ["vl"]

    private static func capitalize(_ token: Substring) -> String {
        if let known = knownCasing[token.lowercased()] { return known }
        if isParameterCount(token) { return token.uppercased() }
        guard let first = token.first, first.isLetter else { return String(token) }
        return first.uppercased() + token.dropFirst()
    }

    /// "4b", "27b", "1.5b", "82m": a parameter count, which reads as "4B" or "82M" the way model
    /// cards print it.
    private static func isParameterCount(_ token: Substring) -> Bool {
        guard token.count >= 2, let last = token.last, last == "b" || last == "m" else { return false }
        let digits = token.dropLast()
        return !digits.isEmpty && digits.allSatisfy { $0.isNumber || $0 == "." } && digits.contains { $0.isNumber }
    }
}

/// The titles the model inventory reports, keyed by id: the one source every surface names a
/// model from. `StudioModelStore` publishes a value with each inventory snapshot; views read it
/// from the environment and presenters take it as a parameter, so nothing names a model from a
/// table that could be stale or shared across windows and tests.
package struct StudioModelTitles: Equatable, Sendable {
    /// No inventory yet: every name falls back to the formatted id.
    package static let none = StudioModelTitles()

    private let byID: [String: String]

    package init(rows: [StudioModelInventoryRow] = []) {
        var names = Dictionary(rows.compactMap { row in row.title.map { (row.id, $0) } }, uniquingKeysWith: { first, _ in first })
        for row in rows {
            for alias in row.aliases where names[alias] == nil {
                names[alias] = row.title
            }
        }
        byID = names
    }

    package subscript(id: String) -> String? {
        byID[id]
    }
}

// MARK: - Inventory rows
package struct StudioModelUsageTerms: Equatable {
    package let summary: String
    package let links: [URL]

    package init(summary: String, links: [URL]) {
        self.summary = summary
        self.links = links
    }
}

package struct StudioModelInventoryRow: Identifiable, Equatable {
    package let id: String
    package let category: String
    package let status: String
    package let size: String
    package let usageTerms: StudioModelUsageTerms?
    package let title: String?
    package let aliases: [String]
    package let summary: String?
    package let estimatedDownloadBytes: Int64?

    package let minimumUnifiedMemoryGB: Int?
    package let recommendedUnifiedMemoryGB: Int?
    package let supported: Bool?
    package let supportReasons: [String]
    package let sourceRepository: String?
    package let publisher: String?
    package let referencedBytes: Int64?
    package let reclaimableBytes: Int64?
    package let sharedBytes: Int64?
    package let externalBytes: Int64?
    /// The model's context window in tokens, when the inventory reports one. Conversation
    /// threads size their transcript budget from it; nil keeps the fixed default budget.
    package let contextWindow: Int?

    package init(
        id: String,
        category: String,
        status: String,
        size: String,
        usageTerms: StudioModelUsageTerms?,
        title: String? = nil,
        aliases: [String] = [],
        summary: String? = nil,
        estimatedDownloadBytes: Int64? = nil,
        minimumUnifiedMemoryGB: Int? = nil,
        recommendedUnifiedMemoryGB: Int? = nil,
        supported: Bool? = nil,
        supportReasons: [String] = [],
        sourceRepository: String? = nil,
        publisher: String? = nil,
        referencedBytes: Int64? = nil,
        reclaimableBytes: Int64? = nil,
        sharedBytes: Int64? = nil,
        externalBytes: Int64? = nil,
        contextWindow: Int? = nil
    ) {
        self.id = id
        self.category = category
        self.status = status
        self.size = size
        self.usageTerms = usageTerms
        self.title = title
        self.aliases = aliases
        self.summary = summary
        self.estimatedDownloadBytes = estimatedDownloadBytes
        self.minimumUnifiedMemoryGB = minimumUnifiedMemoryGB
        self.recommendedUnifiedMemoryGB = recommendedUnifiedMemoryGB
        self.supported = supported
        self.supportReasons = supportReasons
        self.sourceRepository = sourceRepository
        self.publisher = publisher
        self.referencedBytes = referencedBytes
        self.reclaimableBytes = reclaimableBytes
        self.sharedBytes = sharedBytes
        self.externalBytes = externalBytes
        self.contextWindow = contextWindow
    }

    package func matchesModelID(_ modelID: String) -> Bool {
        id == modelID || aliases.contains(modelID)
    }

    package var isInstalled: Bool {
        status.lowercased() == "installed"
    }

    /// Not on this Mac at all, as opposed to present but invalid, offline, or awaiting
    /// conversion — the one status a pull answers.
    package var isMissing: Bool {
        status.lowercased() == "missing"
    }

    package var displayedSize: String {
        guard !isInstalled, let estimatedDownloadBytes else {
            return size
        }
        return ByteCountFormatter.string(fromByteCount: estimatedDownloadBytes, countStyle: .file)
    }
}
