import Foundation

/// How spoken replies are synthesized in Chat ▸ Voice Router.
package enum StudioVoiceSpeechMode: String, Codable, Equatable, Sendable, CaseIterable {
    case autoNeuralThenSystem = "auto"
    case systemInstant = "system"
    case muted = "muted"

    package var title: String {
        switch self {
        case .autoNeuralThenSystem: return "Local Neural TTS (System fallback)"
        case .systemInstant: return "System Voice (Instant)"
        case .muted: return "Muted"
        }
    }
}

/// How linked function tools participate in `mere.run speech route`.
package enum StudioVoiceToolMode: String, Codable, Equatable, Sendable, CaseIterable {
    case safeConfirm = "safe_confirm"
    case directAuto = "direct_auto"
    case off = "off"

    package var title: String {
        switch self {
        case .safeConfirm: return "Safe Confirm (VoiceToolSession)"
        case .directAuto: return "Direct Auto-Execute"
        case .off: return "Off (Conversation Only)"
        }
    }

    package var shortLabel: String {
        switch self {
        case .safeConfirm: return "Safe confirm"
        case .directAuto: return "Auto-run"
        case .off: return "Off"
        }
    }
}

/// Persisted settings for the Chat ▸ Voice Router workspace (`mere.run speech route`).
package struct StudioVoiceRouterSettings: Codable, Equatable, Sendable {
    package static let defaultCompactModel = "text-chat-gemma4-26b-a4b-nvfp4"
    package static let defaultCompactEndpoint = "http://127.0.0.1:8080"
    package static let defaultFallbackEndpoint = "http://127.0.0.1:18971"

    package var compactModel: String
    package var compactEndpoint: String
    package var fallbackEndpoint: String
    package var attachAudio: Bool
    package var verifyBystanders: Bool
    package var releaseTranscription: Bool
    package var speakReplies: Bool
    package var speechMode: StudioVoiceSpeechMode
    package var ttsModel: String
    package var toolMode: StudioVoiceToolMode
    package var tools: [StudioVoiceLinkedTool]
    package var silenceTimeoutMs: Int
    package var allowHandsFreeBargeIn: Bool
    package var useNeuralTurnDetection: Bool
    package var decisionModel: String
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
        speechMode: StudioVoiceSpeechMode = .autoNeuralThenSystem,
        ttsModel: String = "",
        toolMode: StudioVoiceToolMode = .safeConfirm,
        tools: [StudioVoiceLinkedTool] = StudioVoiceLinkedTool.builtInDefaults(),
        silenceTimeoutMs: Int = 850,
        allowHandsFreeBargeIn: Bool = false,
        useNeuralTurnDetection: Bool = false,
        decisionModel: String = "speech-dialog-dcn-1-7b-coreml",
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
        self.speechMode = speechMode
        self.ttsModel = ttsModel
        self.toolMode = toolMode
        self.tools = tools
        self.silenceTimeoutMs = silenceTimeoutMs
        self.allowHandsFreeBargeIn = allowHandsFreeBargeIn
        self.useNeuralTurnDetection = useNeuralTurnDetection
        self.decisionModel = decisionModel
        self.maxTokens = maxTokens
        self.timeout = timeout
    }

    private enum CodingKeys: String, CodingKey {
        case compactModel, compactEndpoint, fallbackEndpoint
        case attachAudio, verifyBystanders, releaseTranscription
        case speakReplies, speechMode, ttsModel
        case toolMode, tools, silenceTimeoutMs, allowHandsFreeBargeIn
        case useNeuralTurnDetection, decisionModel
        case maxTokens, timeout
    }

    package init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        compactModel = try container.decodeIfPresent(String.self, forKey: .compactModel) ?? Self.defaultCompactModel
        compactEndpoint = try container.decodeIfPresent(String.self, forKey: .compactEndpoint) ?? Self.defaultCompactEndpoint
        fallbackEndpoint = try container.decodeIfPresent(String.self, forKey: .fallbackEndpoint) ?? Self.defaultFallbackEndpoint
        attachAudio = try container.decodeIfPresent(Bool.self, forKey: .attachAudio) ?? true
        verifyBystanders = try container.decodeIfPresent(Bool.self, forKey: .verifyBystanders) ?? false
        releaseTranscription = try container.decodeIfPresent(Bool.self, forKey: .releaseTranscription) ?? false
        speakReplies = try container.decodeIfPresent(Bool.self, forKey: .speakReplies) ?? true
        speechMode = try container.decodeIfPresent(StudioVoiceSpeechMode.self, forKey: .speechMode)
            ?? (speakReplies ? .autoNeuralThenSystem : .muted)
        ttsModel = try container.decodeIfPresent(String.self, forKey: .ttsModel) ?? ""
        toolMode = try container.decodeIfPresent(StudioVoiceToolMode.self, forKey: .toolMode) ?? .safeConfirm
        tools = try container.decodeIfPresent([StudioVoiceLinkedTool].self, forKey: .tools)
            ?? StudioVoiceLinkedTool.builtInDefaults()
        silenceTimeoutMs = try container.decodeIfPresent(Int.self, forKey: .silenceTimeoutMs) ?? 850
        allowHandsFreeBargeIn = try container.decodeIfPresent(Bool.self, forKey: .allowHandsFreeBargeIn) ?? false
        useNeuralTurnDetection = try container.decodeIfPresent(Bool.self, forKey: .useNeuralTurnDetection) ?? false
        decisionModel = try container.decodeIfPresent(String.self, forKey: .decisionModel) ?? "speech-dialog-dcn-1-7b-coreml"
        maxTokens = try container.decodeIfPresent(Int.self, forKey: .maxTokens) ?? 512
        timeout = try container.decodeIfPresent(Int.self, forKey: .timeout) ?? 180
    }

    package static let recommendedDecisionModels: [(id: String, title: String)] = [
        ("speech-dialog-dcn-1-7b-coreml", "Dialog-DCN-1 1.7B Faithful (2.7 GB · ANE)"),
        ("speech-dialog-dcn-1-7b-coreml-small", "Dialog-DCN-1 1.7B Small (2.2 GB · ANE)"),
    ]

    package var activeTools: [StudioVoiceLinkedTool] {
        guard toolMode != .off else { return [] }
        return tools.filter { $0.isEnabled && $0.toOpenAITool() != nil }
    }

    package var activeToolSchemas: [StudioVoiceToolSchema] {
        activeTools.compactMap { $0.toOpenAITool() }
    }

    package static let recommendedCompactModels: [(id: String, title: String)] = [
        ("text-chat-gemma4-26b-a4b-nvfp4", "Gemma 4 26B-A4B NVFP4 (Recommended)"),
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
        package let transcript: String?
        package let includeAssistantEntry: Bool

        private enum CodingKeys: String, CodingKey {
            case audio
            case assistantText = "assistant_text"
            case transcript
        }

        package init(
            audio: String,
            assistantText: String? = nil,
            transcript: String? = nil,
            includeAssistantEntry: Bool = false
        ) {
            self.audio = audio
            self.assistantText = assistantText
            self.transcript = transcript
            self.includeAssistantEntry = includeAssistantEntry || assistantText != nil
        }

        package func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(audio, forKey: .audio)
            if includeAssistantEntry {
                try container.encode(assistantText, forKey: .assistantText)
            }
            if let transcript, !transcript.isEmpty {
                try container.encode(transcript, forKey: .transcript)
            }
        }
    }

    package let turns: [Turn]
    package let tools: [StudioVoiceToolSchema]?
    package let toolChoice: String?
    package let toolSession: StudioVoiceToolSessionState?

    private enum CodingKeys: String, CodingKey {
        case turns
        case tools
        case toolChoice = "tool_choice"
        case toolSession = "tool_session"
    }

    package init(
        turns: [Turn],
        tools: [StudioVoiceToolSchema]? = nil,
        toolChoice: String? = nil,
        toolSession: StudioVoiceToolSessionState? = nil
    ) {
        self.turns = turns
        self.tools = tools
        self.toolChoice = toolChoice
        self.toolSession = toolSession
    }
}

/// Typed decoder for machine-readable JSON emitted on stdout by `mere.run speech route`.
package struct StudioVoiceRouteOutput: Decodable, Equatable, Sendable {
    package struct Reply: Decodable, Equatable, Sendable {
        package let answer: String
        package let finishReason: String?
        package let seconds: Double
        package let toolCalls: [StudioVoiceToolCall]?

        private enum CodingKeys: String, CodingKey {
            case answer
            case finishReason = "finish_reason"
            case seconds
            case toolCalls = "tool_calls"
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
    package let toolSession: StudioVoiceToolSessionState?
    package let toolSessionStatus: String?
    package let modelRequests: Int?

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
        case toolSession = "tool_session"
        case toolSessionStatus = "tool_session_status"
        case modelRequests = "model_requests"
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
    package let toolSessionStatus: String?
    package let modelRequests: Int?
    package let proposedToolCalls: [StudioVoiceToolCall]
    package var toolExecutions: [StudioVoiceToolExecutionRecord]
    package let aneDecision: StudioVoiceDecisionResult?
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
        toolSessionStatus: String? = nil,
        modelRequests: Int? = nil,
        proposedToolCalls: [StudioVoiceToolCall] = [],
        toolExecutions: [StudioVoiceToolExecutionRecord] = [],
        aneDecision: StudioVoiceDecisionResult? = nil,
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
        self.toolSessionStatus = toolSessionStatus
        self.modelRequests = modelRequests
        self.proposedToolCalls = proposedToolCalls
        self.toolExecutions = toolExecutions
        self.aneDecision = aneDecision
        self.createdAt = createdAt
    }

    private enum CodingKeys: String, CodingKey {
        case id, audioPath, transcript, reply, route, reason, acousticNote
        case compactModel, transcriptionSeconds, replySeconds, totalSeconds
        case toolSessionStatus, modelRequests, proposedToolCalls, toolExecutions, aneDecision, createdAt
    }

    package init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(UUID.self, forKey: .id)
        audioPath = try container.decode(String.self, forKey: .audioPath)
        transcript = try container.decode(String.self, forKey: .transcript)
        reply = try container.decode(String.self, forKey: .reply)
        route = try container.decode(StudioVoiceRouteKind.self, forKey: .route)
        reason = try container.decode(String.self, forKey: .reason)
        acousticNote = try container.decodeIfPresent(String.self, forKey: .acousticNote)
        compactModel = try container.decode(String.self, forKey: .compactModel)
        transcriptionSeconds = try container.decode(Double.self, forKey: .transcriptionSeconds)
        replySeconds = try container.decode(Double.self, forKey: .replySeconds)
        totalSeconds = try container.decode(Double.self, forKey: .totalSeconds)
        toolSessionStatus = try container.decodeIfPresent(String.self, forKey: .toolSessionStatus)
        modelRequests = try container.decodeIfPresent(Int.self, forKey: .modelRequests)
        proposedToolCalls = try container.decodeIfPresent([StudioVoiceToolCall].self, forKey: .proposedToolCalls) ?? []
        toolExecutions = try container.decodeIfPresent([StudioVoiceToolExecutionRecord].self, forKey: .toolExecutions) ?? []
        aneDecision = try container.decodeIfPresent(StudioVoiceDecisionResult.self, forKey: .aneDecision)
        createdAt = try container.decode(Date.self, forKey: .createdAt)
    }
}

/// Durable multi-turn Voice Router session persisted as JSON under Application Support.
package struct StudioVoiceSessionDocument: Identifiable, Codable, Equatable, Sendable {
    package let id: UUID
    package var title: String
    package var turns: [StudioVoiceTurn]
    package var toolSessionState: StudioVoiceToolSessionState?
    package var executedCallIDs: [String]
    package var createdAt: Date
    package var updatedAt: Date

    package init(
        id: UUID = UUID(),
        title: String = "New voice session",
        turns: [StudioVoiceTurn] = [],
        toolSessionState: StudioVoiceToolSessionState? = nil,
        executedCallIDs: [String] = [],
        createdAt: Date = Date(),
        updatedAt: Date = Date()
    ) {
        self.id = id
        self.title = title
        self.turns = turns
        self.toolSessionState = toolSessionState
        self.executedCallIDs = executedCallIDs
        self.createdAt = createdAt
        self.updatedAt = updatedAt
    }

    private enum CodingKeys: String, CodingKey {
        case id, title, turns, toolSessionState, executedCallIDs, createdAt, updatedAt
    }

    package init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(UUID.self, forKey: .id)
        title = try container.decode(String.self, forKey: .title)
        turns = try container.decode([StudioVoiceTurn].self, forKey: .turns)
        toolSessionState = try container.decodeIfPresent(StudioVoiceToolSessionState.self, forKey: .toolSessionState)
        executedCallIDs = try container.decodeIfPresent([String].self, forKey: .executedCallIDs) ?? []
        createdAt = try container.decode(Date.self, forKey: .createdAt)
        updatedAt = try container.decode(Date.self, forKey: .updatedAt)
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

    package var recordingsDirectory: URL {
        rootDirectory.appendingPathComponent("Recordings", isDirectory: true)
    }

    package var notesDirectory: URL {
        rootDirectory.appendingPathComponent("Notes", isDirectory: true)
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
