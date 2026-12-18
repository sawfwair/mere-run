import Foundation

/// Persisted settings for the Chat ▸ Voice Router workspace (`mere.run speech route`).
package struct StudioVoiceRouterSettings: Codable, Equatable, Sendable {
    package static let defaultCompactModel = "text-chat-gemma4-turbo"
    package static let defaultCompactEndpoint = "http://127.0.0.1:8080"
    package static let defaultFallbackEndpoint = "http://127.0.0.1:18971"

    package var compactModel: String
    package var compactEndpoint: String
    package var fallbackEndpoint: String
    package var attachAudio: Bool
    package var verifyBystanders: Bool
    package var releaseTranscription: Bool
    package var speakReplies: Bool
    package var maxTokens: Int
    package var timeout: Int

    package init(
        compactModel: String = Self.defaultCompactModel,
        compactEndpoint: String = Self.defaultCompactEndpoint,
        fallbackEndpoint: String = Self.defaultFallbackEndpoint,
        attachAudio: Bool = true,
        verifyBystanders: Bool = false,
        releaseTranscription: Bool = false,
        speakReplies: Bool = true,
        maxTokens: Int = 512,
        timeout: Int = 180
    ) {
        self.compactModel = compactModel
        self.compactEndpoint = compactEndpoint
        self.fallbackEndpoint = fallbackEndpoint
        self.attachAudio = attachAudio
        self.verifyBystanders = verifyBystanders
        self.releaseTranscription = releaseTranscription
        self.speakReplies = speakReplies
        self.maxTokens = maxTokens
        self.timeout = timeout
    }

    package static let recommendedCompactModels: [(id: String, title: String)] = [
        ("text-chat-gemma4-turbo", "Gemma 4 26B-A4B NVFP4 (Recommended)"),
        ("text-chat-gemma4-12b-4bit", "Gemma 4 12B 4-bit"),
        ("text-chat-gemma4-e4b-4bit", "Gemma 4 E4B 4-bit"),
    ]
}

/// Typed manifest written to disk and passed to `mere.run speech route <manifest>`.
/// Conversational runs pass the compact model via `--compact-model` (manifest `compact_model`
/// is reserved by the CLI for `tool_session` manifests).
package struct StudioVoiceRouteManifest: Encodable, Equatable, Sendable {
    package struct Turn: Encodable, Equatable, Sendable {
        package let audio: String
        package let assistantText: String?
        package let includeAssistantEntry: Bool

        private enum CodingKeys: String, CodingKey {
            case audio
            case assistantText = "assistant_text"
        }

        package init(audio: String, assistantText: String? = nil, includeAssistantEntry: Bool = false) {
            self.audio = audio
            self.assistantText = assistantText
            self.includeAssistantEntry = includeAssistantEntry || assistantText != nil
        }

        package func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(audio, forKey: .audio)
            if includeAssistantEntry {
                try container.encode(assistantText, forKey: .assistantText)
            }
        }
    }

    package let turns: [Turn]

    package init(turns: [Turn]) {
        self.turns = turns
    }
}

/// Typed decoder for machine-readable JSON emitted on stdout by `mere.run speech route`.
package struct StudioVoiceRouteOutput: Decodable, Equatable, Sendable {
    package struct Reply: Decodable, Equatable, Sendable {
        package let answer: String
        package let finishReason: String?
        package let seconds: Double

        private enum CodingKeys: String, CodingKey {
            case answer
            case finishReason = "finish_reason"
            case seconds
        }
    }

    package let route: String
    package let reason: String
    package let fallbackRequests: Int
    package let transcripts: [String]
    package let reply: Reply
    package let transcriptionSeconds: Double
    package let detectionSeconds: Double
    package let totalSeconds: Double
    package let acousticNotes: [String?]?

    private enum CodingKeys: String, CodingKey {
        case route
        case reason
        case fallbackRequests = "fallback_requests"
        case transcripts
        case reply
        case transcriptionSeconds = "transcription_seconds"
        case detectionSeconds = "detection_seconds"
        case totalSeconds = "total_seconds"
        case acousticNotes = "acoustic_notes"
    }
}

/// Which inference path served a turn in the Voice Router conversation.
package enum StudioVoiceRouteKind: String, Codable, Equatable, Sendable {
    case compact = "small"
    case fallback = "sov"

    package init(rawRoute: String) {
        self = rawRoute.lowercased() == "sov" ? .fallback : .compact
    }

    package var badgeTitle: String {
        switch self {
        case .compact: return "Local · Compact"
        case .fallback: return "Escalated · SOV Mixed"
        }
    }
}

/// One completed spoken exchange in a Voice Router session.
package struct StudioVoiceTurn: Identifiable, Codable, Equatable, Sendable {
    package let id: UUID
    package let audioPath: String
    package let transcript: String
    package let reply: String
    package let route: StudioVoiceRouteKind
    package let reason: String
    package let acousticNote: String?
    package let compactModel: String
    package let transcriptionSeconds: Double
    package let replySeconds: Double
    package let totalSeconds: Double
    package let createdAt: Date

    package init(
        id: UUID = UUID(),
        audioPath: String,
        transcript: String,
        reply: String,
        route: StudioVoiceRouteKind,
        reason: String,
        acousticNote: String?,
        compactModel: String,
        transcriptionSeconds: Double,
        replySeconds: Double,
        totalSeconds: Double,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.audioPath = audioPath
        self.transcript = transcript
        self.reply = reply
        self.route = route
        self.reason = reason
        self.acousticNote = acousticNote
        self.compactModel = compactModel
        self.transcriptionSeconds = transcriptionSeconds
        self.replySeconds = replySeconds
        self.totalSeconds = totalSeconds
        self.createdAt = createdAt
    }
}

/// Durable multi-turn Voice Router session persisted as JSON under Application Support.
package struct StudioVoiceSessionDocument: Identifiable, Codable, Equatable, Sendable {
    package let id: UUID
    package var title: String
    package var turns: [StudioVoiceTurn]
    package var createdAt: Date
    package var updatedAt: Date

    package init(
        id: UUID = UUID(),
        title: String = "New voice session",
        turns: [StudioVoiceTurn] = [],
        createdAt: Date = Date(),
        updatedAt: Date = Date()
    ) {
        self.id = id
        self.title = title
        self.turns = turns
        self.createdAt = createdAt
        self.updatedAt = updatedAt
    }
}

/// Pure CLI argument builder for `mere.run speech route`.
package enum StudioVoiceRouterCommand {
    package static func arguments(manifestPath: String, settings: StudioVoiceRouterSettings) -> [String] {
        var args = ["speech", "route", manifestPath]
        let compactEndpoint = settings.compactEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        if !compactEndpoint.isEmpty {
            args += ["--compact-endpoint", compactEndpoint]
        }
        let fallbackEndpoint = settings.fallbackEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        if !fallbackEndpoint.isEmpty {
            args += ["--fallback-endpoint", fallbackEndpoint]
        }
        let compactModel = settings.compactModel.trimmingCharacters(in: .whitespacesAndNewlines)
        if !compactModel.isEmpty {
            args += ["--compact-model", compactModel]
        }
        args += ["--max-tokens", String(max(1, settings.maxTokens))]
        args += ["--timeout", String(max(1, settings.timeout))]
        if settings.attachAudio {
            args.append("--attach-audio")
        }
        if settings.verifyBystanders {
            args.append("--verify-bystanders")
        }
        if settings.releaseTranscription {
            args.append("--release-transcription")
        }
        return args
    }
}

/// Persistence for Voice Router sessions under Application Support/MereRun/VoiceRouter.
package struct StudioVoiceSessionStore: Sendable {
    package let rootDirectory: URL

    package init(rootDirectory: URL? = nil) {
        if let rootDirectory {
            self.rootDirectory = rootDirectory
        } else {
            let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            self.rootDirectory = appSupport
                .appendingPathComponent("MereRun", isDirectory: true)
                .appendingPathComponent("VoiceRouter", isDirectory: true)
        }
    }

    package func loadAll() -> [StudioVoiceSessionDocument] {
        let fm = FileManager.default
        guard let urls = try? fm.contentsOfDirectory(
            at: rootDirectory,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else { return [] }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return urls
            .filter { $0.pathExtension == "json" && $0.lastPathComponent != "manifest.json" }
            .compactMap { url in
                guard let data = try? Data(contentsOf: url) else { return nil }
                return try? decoder.decode(StudioVoiceSessionDocument.self, from: data)
            }
            .sorted { $0.updatedAt > $1.updatedAt }
    }

    package func save(_ document: StudioVoiceSessionDocument) throws {
        try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(document)
        let url = rootDirectory.appendingPathComponent("\(document.id.uuidString).json")
        try data.write(to: url, options: .atomic)
    }

    package func delete(id: UUID) {
        let url = rootDirectory.appendingPathComponent("\(id.uuidString).json")
        try? FileManager.default.removeItem(at: url)
    }

    package func writeManifest(_ manifest: StudioVoiceRouteManifest, sessionID: UUID) throws -> URL {
        let dir = rootDirectory.appendingPathComponent("Manifests", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(manifest)
        let url = dir.appendingPathComponent("\(sessionID.uuidString)-manifest.json")
        try data.write(to: url, options: .atomic)
        return url
    }
}
