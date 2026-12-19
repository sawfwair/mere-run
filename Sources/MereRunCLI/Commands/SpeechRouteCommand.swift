import ArgumentParser
import AudioDialogDCNModel
import Foundation
import MediaIO
import MereRunCore

struct SpeechRoute: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "route",
        abstract: "Route a recorded conversation between compact speech models and SOV Mixed."
    )

    @Argument(help: "JSON manifest with recorded user turns and prior assistant replies.")
    var conversation: String

    @Option(help: "Loopback mere.run API serving Gemma 4 12B and Parakeet.")
    var compactEndpoint = VoiceRouteClient.compactAddress

    @Option(help: "Loopback mere.run API serving SOV Mixed.")
    var fallbackEndpoint = VoiceRouteClient.fallbackAddress

    @Option(help: "Override the compact chat model ID sent to the compact server.")
    var compactModel: String?

    @Option(help: "Maximum tokens for the final reply.")
    var maxTokens = VoiceRouteClient.defaultMaxTokens

    @Option(help: "Timeout in seconds for each model request.")
    var timeout = VoiceRouteClient.defaultTimeout

    @Flag(help: "Ask the compact server to release Parakeet after the final transcription.")
    var releaseTranscription = false

    @Flag(help: "Experimentally check the final recording for bystander speech before a compact conversational reply.")
    var verifyBystanders = false

    @Flag(help: "Probe user recordings via the compact acoustic projector and inject non-trivial background/tone notes into conversational replies.")
    var attachAudio = false

    @Option(help: "Optional Dialog-DCN Core ML model ID or local path for ~50 ms ANE turn/bystander/tone analysis.")
    var decisionModel: String?

    struct Manifest: Decodable {
        struct Turn: Decodable {
            let audio: String
            let assistantText: String?
            let transcript: String?
            let hasAssistantEntry: Bool

            enum CodingKeys: String, CodingKey {
                case audio, transcript
                case assistantText = "assistant_text"
            }

            init(from decoder: Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                audio = try container.decode(String.self, forKey: .audio)
                assistantText = try container.decodeIfPresent(String.self, forKey: .assistantText)
                transcript = try container.decodeIfPresent(String.self, forKey: .transcript)
                hasAssistantEntry = container.contains(.assistantText)
            }
        }

        let turns: [Turn]
        let tools: [OpenAIChatTool]?
        let toolChoice: OpenAIChatToolChoice?
        let toolSession: VoiceToolSession?
        let compactModel: String?

        enum CodingKeys: String, CodingKey {
            case turns, tools
            case toolChoice = "tool_choice"
            case toolSession = "tool_session"
            case compactModel = "compact_model"
        }

        static func read(at url: URL) throws -> Manifest {
            let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: url))
            guard !manifest.turns.isEmpty,
                  manifest.turns.dropLast().allSatisfy({
                      $0.hasAssistantEntry && $0.assistantText?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != true
                  }) else {
                throw ValidationError("Provide at least one user recording. Set assistant_text on prior turns to the actual reply or null.")
            }
            if manifest.toolSession != nil {
                guard manifest.tools?.isEmpty == false,
                      manifest.toolChoice == nil || manifest.toolChoice == .mode("auto"),
                      manifest.compactModel?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != true else {
                    throw ValidationError("tool_session requires tools and automatic tool choice. compact_model must be nonempty.")
                }
            } else if manifest.compactModel != nil {
                throw ValidationError("compact_model is available with tool_session.")
            }
            return manifest
        }

        func audioURLs(relativeTo manifest: URL) throws -> [URL] {
            try turns.map { turn in
                let parent = manifest.deletingLastPathComponent()
                let path = (turn.audio as NSString).expandingTildeInPath
                let audio = URL(fileURLWithPath: path, relativeTo: parent).standardizedFileURL.resolvingSymlinksInPath()
                guard ["wav", "mp3"].contains(audio.pathExtension.lowercased()),
                      try audio.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                    throw ValidationError("Audio must be a WAV or MP3 file: \(audio.path)")
                }
                return audio
            }
        }

        func history(prompt: String, user: (Int) -> OpenAIChatMessage) -> [OpenAIChatMessage] {
            var messages = [OpenAIChatMessage(role: "system", content: prompt)]
            for (index, turn) in turns.enumerated() {
                messages.append(user(index))
                if index < turns.count - 1, let reply = turn.assistantText {
                    messages.append(OpenAIChatMessage(role: "assistant", content: reply))
                }
            }
            return messages
        }
    }

    struct Result: Encodable {
        let route: String
        let reason: String
        let fallbackRequests: Int
        let detector: SpokenCorrectionDecision
        let transcripts: [String]
        let bystanderCut: VoiceBystanderCheck.Cut?
        let reply: VoiceRouteClient.Reply
        let transcriptionSeconds: Double
        let detectionSeconds: Double
        let totalSeconds: Double
        var toolSession: VoiceToolSession?
        var toolSessionStatus: VoiceToolSession.Status?
        var modelRequests: Int?
        var acousticNotes: [String?]?
        var decisionAnalysis: DialogDCNVoiceTurnAnalysis?
    }

    func validate() throws {
        guard VoiceRouteClient.localEndpoint(compactEndpoint) != nil,
              VoiceRouteClient.localEndpoint(fallbackEndpoint) != nil else {
            throw ValidationError("Both model endpoints must be loopback HTTP origins.")
        }
        guard maxTokens > 0, timeout > 0 else {
            throw ValidationError("--max-tokens and --timeout must be positive.")
        }
        if let compactModel, compactModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw ValidationError("--compact-model must not be empty.")
        }
    }

    func run() async throws {
        guard let compact = VoiceRouteClient.localEndpoint(compactEndpoint),
              let fallback = VoiceRouteClient.localEndpoint(fallbackEndpoint) else {
            throw ValidationError("Both model endpoints must be loopback HTTP origins.")
        }
        let path = URL(fileURLWithPath: (conversation as NSString).expandingTildeInPath)
        let manifest = try Manifest.read(at: path)
        let audio = try manifest.audioURLs(relativeTo: path)
        let client = VoiceRouteClient(
            compactEndpoint: compact, fallbackEndpoint: fallback, timeout: timeout,
            apiKey: ProcessInfo.processInfo.environment["MERERUN_API_KEY"],
            compactModel: compactModel
        )
        let result = try await route(manifest: manifest, audio: audio, client: client, policy: SpokenCorrectionPolicy())
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.keyEncodingStrategy = .convertToSnakeCase
        print(String(decoding: try encoder.encode(result), as: UTF8.self))
    }

    private func route(
        manifest: Manifest, audio: [URL], client: VoiceRouteClient, policy: SpokenCorrectionPolicy
    ) async throws -> Result {
        let started = ContinuousClock.now
        var transcripts: [String] = []
        var finalTranscription: OpenAIAudioTranscriptionResponse?
        let detector: SpokenCorrectionDecision
        var reason: String
        var transcriptionFailed = false
        let conversational = manifest.tools?.isEmpty != false && manifest.toolChoice == nil
        do {
            for (index, path) in audio.enumerated() {
                let final = index == audio.count - 1
                if !final, manifest.toolSession != nil, let cached = manifest.turns[index].transcript {
                    transcripts.append(cached)
                    continue
                }
                let includeSegments = final && verifyBystanders && conversational
                let response = try await client.transcribe(
                    path, releaseAfterUse: final && releaseTranscription, includeSegments: includeSegments,
                    retryEmptyTranscript: final && conversational && transcripts.allSatisfy { !$0.isEmpty }
                )
                transcripts.append(response.text)
                if includeSegments { finalTranscription = response }
            }
        } catch {
            try Task.checkCancellation()
            transcriptionFailed = true
        }
        let transcriptionSeconds = VoiceRouteClient.elapsed(since: started)
        if let session = manifest.toolSession {
            guard !transcriptionFailed, let latest = transcripts.last else {
                throw VoiceRouteClient.ServiceError(stage: "Tool session", detail: "Could not transcribe the recording.")
            }
            return try await routeToolSession(
                session, manifest: manifest, audio: audio, transcripts: transcripts, latest: latest,
                client: client, transcriptionSeconds: transcriptionSeconds, started: started
            )
        }
        var detecting = ContinuousClock.now
        let tools = manifest.tools ?? []
        if !transcriptionFailed, !tools.isEmpty,
           let cancellation = try await policy.toolCancellation(in: transcripts, confirm: client.confirmToolCancellation) {
            let reply = VoiceRouteClient.Reply(answer: "Okay, request withdrawn.", finishReason: "stop", seconds: 0, toolCalls: nil)
            return Result(route: "small", reason: cancellation.reason, fallbackRequests: 0, detector: cancellation,
                          transcripts: transcripts,
                          bystanderCut: nil, reply: reply,
                          transcriptionSeconds: transcriptionSeconds, detectionSeconds: VoiceRouteClient.elapsed(since: detecting),
                          totalSeconds: VoiceRouteClient.elapsed(since: started))
        }
        let earlyEndingCheck = releaseTranscription && !verifyBystanders && conversational
            && maxTokens >= VoiceRouteClient.defaultMaxTokens
        var earlyEnding: VoiceReplyEnding?
        let compactMessages: [OpenAIChatMessage]
        if transcriptionFailed {
            compactMessages = []
            detector = SpokenCorrectionDecision(reason: "transcription_unavailable")
        } else {
            let prompt = !tools.isEmpty ? policy.replyInstruction
                : policy.compactReplyInstruction(for: transcripts.last, turnCount: transcripts.count)
            compactMessages = manifest.history(prompt: prompt) {
                OpenAIChatMessage(role: "user", content: transcripts[$0])
            }
            if earlyEndingCheck {
                earlyEnding = try await verifiedReplyEnding(in: compactMessages, audio: audio, client: client)
                detecting = ContinuousClock.now
            }
            do {
                detector = try await policy.assess(
                    Array(compactMessages.dropFirst()), useCandidateRouting: conversational
                ) { instruction, payload, budget in
                    let reply = try await client.complete([
                        OpenAIChatMessage(role: "system", content: instruction),
                        OpenAIChatMessage(role: "user", content: payload),
                    ], maxTokens: budget)
                    return reply.incomplete ? nil : reply.answer
                }
            } catch {
                try Task.checkCancellation()
                detector = SpokenCorrectionDecision(reason: "detector_unavailable")
            }
        }
        let detectionSeconds = VoiceRouteClient.elapsed(since: detecting)
        reason = detector.reason
        let correctionArguments = VoiceRouteClient.correctionToolArguments(for: tools, choice: manifest.toolChoice)
        let toolCorrection = correctionArguments.isEmpty ? nil : policy.toolCorrectionEvidence(for: detector, transcripts: transcripts)
        let triesCompactSpokenEdit = Self.keepsCompactSpokenEdit(
            compactModel: client.defaultCompactModel,
            conversational: conversational,
            detectorReason: detector.reason
        )
        let triesStackedCorrection = conversational && detector.reason == "stacked_spoken_corrections"
        if detector.keepsCompact || triesStackedCorrection || triesCompactSpokenEdit || toolCorrection != nil {
            do {
                let closing: VoiceReplyEnding?
                if earlyEndingCheck {
                    closing = earlyEnding
                } else if conversational, maxTokens >= VoiceRouteClient.defaultMaxTokens {
                    closing = try await verifiedReplyEnding(in: compactMessages, audio: audio, client: client)
                } else {
                    closing = nil
                }
                var replyMessages = compactMessages
                let edit: VoiceBystanderCheck.Edit?
                if let response = finalTranscription, let recording = audio.last {
                    edit = try? await VoiceBystanderCheck.review(recording, transcription: response, client: client)
                    try Task.checkCancellation()
                } else {
                    edit = nil
                }
                if let edit, let latest = replyMessages.indices.last {
                    replyMessages[latest].content = edit.transcript
                    replyMessages[0].content = policy.compactReplyInstruction(for: edit.transcript, turnCount: transcripts.count)
                }
                var acousticNotes: [String?]?
                if attachAudio, conversational {
                    #if canImport(SoundAnalysis)
                    let observations = VoiceAcousticNotes.analyzeRecordings(audio, transcripts: transcripts)
                    #else
                    var observations: [VoiceAcousticNotes.TurnObservation] = []
                    observations.reserveCapacity(audio.count)
                    for recording in audio {
                        observations.append(try await client.probeAcousticNote(recording))
                    }
                    #endif
                    acousticNotes = VoiceAcousticNotes.notes(from: observations)
                } else {
                    acousticNotes = nil
                }
                let decisionAnalysis = await Self.runDecisionAnalysis(
                    decisionModel: decisionModel,
                    manifest: manifest,
                    audio: audio,
                    transcripts: transcripts
                )
                if let decisionAnalysis,
                   attachAudio,
                   conversational,
                   decisionAnalysis.toneProbability >= 0.65,
                   !decisionAnalysis.tone.localizedCaseInsensitiveContains("Calm or neutral") {
                    var notes = acousticNotes ?? [String?](repeating: nil, count: audio.count)
                    if let lastIdx = notes.indices.last {
                        let dcnTone = decisionAnalysis.tone.trimmingCharacters(in: CharacterSet(charactersIn: ". "))
                        if let existing = notes[lastIdx], !existing.isEmpty {
                            notes[lastIdx] = existing.replacingOccurrences(of: "]", with: "; vocal_tone=\(dcnTone)]")
                        } else {
                            notes[lastIdx] = "[Acoustic note: vocal_tone=\(dcnTone)]"
                        }
                    }
                    acousticNotes = notes
                }
                if triesCompactSpokenEdit, !replyMessages.isEmpty, replyMessages[0].role == "system" {
                    replyMessages[0].content = Self.compactSpokenEditInstruction
                }
                let reply = try await compactReply(
                    replyMessages, manifest: manifest, client: client, policy: policy, closing: closing,
                    repairTranscripts: conversational && edit == nil ? transcripts : nil,
                    acousticNotes: acousticNotes ?? [],
                    directSpokenEdit: triesCompactSpokenEdit
                )
                if reply.incomplete || (conversational && reply.hasUnfinishedNumberedList) {
                    reason = "incomplete_answer"
                } else if let toolCorrection, !reply.supportsCorrection(toolCorrection, argumentNames: correctionArguments) {
                    reason = "unverified_tool_call"
                } else if try await client.verifyRequiredToolCalls(
                    reply, choice: manifest.toolChoice, history: Array(compactMessages.dropFirst()), tools: tools
                ) {
                    let compactReason = toolCorrection == nil ? reason : "verified_tool_correction"
                    return Result(route: "small", reason: compactReason, fallbackRequests: 0, detector: detector,
                                  transcripts: transcripts,
                                  bystanderCut: edit?.cut, reply: reply,
                                  transcriptionSeconds: transcriptionSeconds, detectionSeconds: detectionSeconds,
                                  totalSeconds: VoiceRouteClient.elapsed(since: started),
                                  acousticNotes: acousticNotes,
                                  decisionAnalysis: decisionAnalysis)
                } else {
                    reason = "unverified_tool_call"
                }
            } catch {
                try Task.checkCancellation()
                reason = "compact_reply_unavailable"
            }
        }
        let audioMessages = manifest.history(prompt: policy.replyInstruction) {
            OpenAIChatMessage(role: "user", audioURLs: [audio[$0].absoluteString])
        }
        let fallback: (reply: VoiceRouteClient.Reply, requests: Int)
        do {
            // Send clean audio-only messages with the base instruction; injecting rough ASR transcripts
            // or a correction rewrite prompt degraded SOV Mixed on multi-turn VOICE_EDITING escalations.
            fallback = try await VoiceRouteClient.completeFallback(
                audioMessages, correctionInstruction: nil, correctionTranscripts: []
            ) {
                try await client.complete($0, maxTokens: maxTokens, fallback: true,
                                          tools: manifest.tools, toolChoice: manifest.toolChoice)
            }
        } catch {
            try Task.checkCancellation()
            throw VoiceRouteClient.ServiceError(
                stage: "SOV fallback required (\(reason))",
                detail: "Check the SOV Mixed server at \(client.fallbackEndpoint.absoluteString). \(error.localizedDescription)"
            )
        }
        let reply = fallback.reply
        guard !reply.incomplete else {
            let detail = reply.finishReason == "length"
                ? "The reply reached the token limit. Increase --max-tokens and retry."
                : "The server returned an empty reply."
            throw VoiceRouteClient.ServiceError(stage: "SOV Mixed", detail: detail)
        }
        guard reply.includesRequiredTool(manifest.toolChoice) else {
            throw VoiceRouteClient.ServiceError(stage: "SOV Mixed", detail: "The reply did not include the required tool call.")
        }
        return Result(route: "sov", reason: reason, fallbackRequests: fallback.requests, detector: detector,
                      transcripts: transcripts, bystanderCut: nil, reply: reply,
                      transcriptionSeconds: transcriptionSeconds, detectionSeconds: detectionSeconds,
                      totalSeconds: VoiceRouteClient.elapsed(since: started))
    }

    private func routeToolSession(
        _ session: VoiceToolSession, manifest: Manifest, audio: [URL], transcripts: [String], latest: String,
        client: VoiceRouteClient, transcriptionSeconds: Double, started: ContinuousClock.Instant
    ) async throws -> Result {
        let tools = manifest.tools ?? []
        let turn = manifest.turns.count - 1
        let priorReply = turn > 0 ? manifest.turns[turn - 1].assistantText : nil
        let targetModel = compactModel ?? manifest.compactModel
        let outcome = try await session.respond(transcript: latest, turn: turn, priorReply: priorReply, tools: tools) { revision in
            if session.firstReply == .structured && revision == nil {
                let prompt = try VoiceToolFirstReply.instruction(tools: tools)
                let messages = manifest.history(prompt: prompt) {
                    OpenAIChatMessage(role: "user", content: transcripts[$0])
                }
                return try await client.complete(
                    messages, maxTokens: maxTokens, responseFormat: .init(type: "json_object"), model: targetModel
                )
            }
            var prompt = VoiceToolSession.instruction
            var available = tools
            var choice: OpenAIChatToolChoice? = .mode("auto")
            if let revision {
                prompt += "\n" + (try VoiceToolSession.revisionInstruction(revision))
                let names = Set(revision.calls.compactMap { $0.function?.name })
                available = tools.filter { tool in tool.function.map { names.contains($0.name) } ?? false }
                if names.count == 1, let name = names.first { choice = .function(name: name) }
            }
            let messages = manifest.history(prompt: prompt) {
                OpenAIChatMessage(role: "user", content: transcripts[$0])
            }
            return try await client.complete(
                messages, maxTokens: maxTokens, tools: available, toolChoice: choice, model: targetModel
            )
        }
        let reason = outcome.status.rawValue
        return Result(route: "small", reason: reason, fallbackRequests: 0,
                      detector: SpokenCorrectionDecision(reason: reason), transcripts: transcripts, bystanderCut: nil,
                      reply: outcome.reply, transcriptionSeconds: transcriptionSeconds, detectionSeconds: 0,
                      totalSeconds: VoiceRouteClient.elapsed(since: started), toolSession: outcome.state,
                      toolSessionStatus: outcome.status, modelRequests: outcome.modelRequests)
    }

    private static func runDecisionAnalysis(
        decisionModel: String?,
        manifest: Manifest,
        audio: [URL],
        transcripts: [String]
    ) async -> DialogDCNVoiceTurnAnalysis? {
        guard let decisionModel, !decisionModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              let latestAudio = audio.last else { return nil }
        #if canImport(CoreML) && os(macOS) && arch(arm64)
        do {
            let localURL = URL(fileURLWithPath: (decisionModel as NSString).expandingTildeInPath)
            let root: URL
            let modelID: String
            if DialogDCNResources.isLocalCheckpoint(localURL) {
                root = localURL
                modelID = localURL.lastPathComponent
            } else {
                let resolved = try await ManagedModelResolver.resolveForRuntime(
                    requestedModel: decisionModel,
                    defaultModelID: DialogDCNResources.faithfulModelID,
                    progress: nil
                )
                root = resolved.url
                modelID = decisionModel
            }
            let variantName = DialogDCNResources.detectedVariant(
                in: root,
                preferred: modelID == DialogDCNResources.imperceptibleModelID ? "imperceptible" : nil
            )
            guard let variant = DialogDCNVariant(rawValue: variantName) else { return nil }
            let decoded = try MediaAudioIO.decode(latestAudio, targetSampleRate: DialogDCNMelSpectrogram.sampleRate, channels: 1)
            guard !decoded.samples.isEmpty else { return nil }
            var messages: [DialogDCNMessage] = []
            for idx in 0..<max(0, manifest.turns.count - 1) {
                if idx < transcripts.count, !transcripts[idx].isEmpty {
                    messages.append(try DialogDCNMessage(role: .user, text: transcripts[idx]))
                }
                if let reply = manifest.turns[idx].assistantText, !reply.isEmpty {
                    messages.append(try DialogDCNMessage(role: .assistant, text: reply))
                }
            }
            messages.append(try DialogDCNMessage(role: .user, audio: decoded.samples))
            let runner = try DialogDCNModel(root: root, variant: variant, preloadLengths: [])
            return try runner.analyzeVoiceTurn(messages: messages, modelID: modelID)
        } catch {
            return nil
        }
        #else
        return nil
        #endif
    }

    private func verifiedReplyEnding(
        in messages: [OpenAIChatMessage], audio: [URL], client: VoiceRouteClient
    ) async throws -> VoiceReplyEnding? {
        guard let candidate = VoiceReplyEnding.candidate(in: messages) else { return nil }
        let verified = try? await candidate.verified(using: audio[candidate.recordingIndex]) {
            try await client.transcribeWAV($0, releaseAfterUse: releaseTranscription)
        }
        try Task.checkCancellation()
        return verified == true ? candidate : nil
    }

    static let compactSpokenEditInstruction = """
    You are a careful voice assistant. The user may revise, add, remove, substitute, or reorder items, \
    quantities, times, or constraints across multiple spoken turns. Track every modification strictly in \
    chronological order from first turn to last turn, applying each explicit correction or cancellation \
    without dropping unchanged earlier details. Give a clear, complete final response.
    """

    static let singleTurnTurboInstruction = """
    You are a careful voice assistant answering a spoken request transcribed by automatic speech recognition. \
    Account naturally for minor speech-recognition homophone or phonetic errors in context. \
    When summing quantities, track a running total step by step so arithmetic stays exact. \
    Give a clear, direct, accurate answer.
    """

    static func keepsCompactSpokenEdit(compactModel: String, conversational: Bool, detectorReason: String) -> Bool {
        guard conversational, compactModel == Gemma4Resources.turboModelId else { return false }
        return detectorReason == "spoken_correction" || detectorReason == "stacked_spoken_corrections"
    }

    static func usesStructuredMultiTurnReply(
        compactModel: String, directSpokenEdit: Bool, hasAcousticNotes: Bool
    ) -> Bool {
        guard !directSpokenEdit else { return false }
        if compactModel == Gemma4Resources.turboModelId {
            return hasAcousticNotes
        }
        return true
    }

    static func isMultipleChoiceTranscript(_ transcript: String) -> Bool {
        let hasA = transcript.firstMatch(of: #/(?i)(?:^|[\s,?.!])a[\).\s:,]\s*\S/#) != nil
        let hasB = transcript.firstMatch(of: #/(?i)(?:^|[\s,?.!])b[\).\s:,]\s*\S/#) != nil
        let hasC = transcript.firstMatch(of: #/(?i)(?:^|[\s,?.!])c[\).\s:,]\s*\S/#) != nil
        let hasD = transcript.firstMatch(of: #/(?i)(?:^|[\s,?.!])d[\).\s:,]\s*\S/#) != nil
        return hasA && hasB && hasC && hasD
    }

    static func extractedOptionLetter(from answer: String) -> String? {
        if let match = answer.matches(of: #/(?i)answer\s+(?:is\s+)?\(?([a-d])\b/#).last {
            return String(match.1).uppercased()
        }
        let trimmed = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        if let match = trimmed.firstMatch(of: #/^\(?([A-Da-d])(?:[\).,:\s]|$)/#) {
            return String(match.1).uppercased()
        }
        return nil
    }

    static func shouldEscalateThinking(
        probe: VoiceRouteClient.UncertaintyProbe,
        directAnswer: String,
        finishReason: String?,
        marginThreshold: Double = 2.5
    ) -> Bool {
        if finishReason == "length" { return true }
        let directChoice = extractedOptionLetter(from: directAnswer)
        if directChoice == nil { return true }
        if let probeChoice = probe.choice, probeChoice != directChoice { return true }
        return probe.margin < marginThreshold
    }

    private func compactReply(
        _ messages: [OpenAIChatMessage], manifest: Manifest, client: VoiceRouteClient, policy: SpokenCorrectionPolicy,
        closing: VoiceReplyEnding?, repairTranscripts: [String]?, acousticNotes: [String?] = [],
        directSpokenEdit: Bool = false
    ) async throws -> VoiceRouteClient.Reply {
        let conversational = manifest.tools?.isEmpty != false && manifest.toolChoice == nil
        var messages = messages
        if conversational, let latest = messages.indices.last {
            messages[latest].content = policy.transcriptForCompactReply(messages[latest].content)
        }
        let hasAcousticNotes = acousticNotes.contains(where: { $0 != nil })
        let useStructured = Self.usesStructuredMultiTurnReply(
            compactModel: client.defaultCompactModel,
            directSpokenEdit: directSpokenEdit,
            hasAcousticNotes: hasAcousticNotes
        )
        if conversational, useStructured, manifest.turns.count > 1, maxTokens >= VoiceRouteClient.defaultMaxTokens {
            let dialogue = Array(messages.dropFirst())
            let annotatedDialogue = hasAcousticNotes
                ? VoiceAcousticNotes.annotatingDialogue(dialogue, notes: acousticNotes)
                : dialogue
            var structuredMessages = try policy.structuredReplyMessages(for: annotatedDialogue, retainFoodRestrictions: true)
            if hasAcousticNotes, !structuredMessages.isEmpty {
                structuredMessages[0].content += "\n" + VoiceAcousticNotes.annotationInstruction
            }
            let structured = try await VoiceRouteClient.attemptOptionalReply {
                try await client.complete(
                    structuredMessages, maxTokens: maxTokens,
                    responseFormat: OpenAIResponseFormat(type: "json_object")
                )
            }
            if let answer = structured?.unpackStructuredAnswer(), !answer.reply.hasUnfinishedNumberedList {
                let count = policy.verifiedReplyLength(constraints: answer.constraints, dialogue: dialogue)
                let reply = try await repairReplyLength(answer.reply, count: count, request: dialogue.last?.content,
                                                        client: client, policy: policy)
                let restrictsPronouns = policy.verifiedPronounRule(constraints: answer.constraints, dialogue: dialogue)
                if let spoken = repairTranscripts, let latest = spoken.last, closing == nil, !restrictsPronouns,
                   reply.finishReason == "stop", reply.toolCalls?.isEmpty != false,
                   !policy.hasSpokenWordLimit(constraints: answer.constraints, dialogue: dialogue) {
                    let history = manifest.turns.dropLast().map(\.assistantText)
                    let checked = [
                        policy.quantityEdits.repairingOrder(reply.answer, with: latest),
                        policy.quantityEdits.repairingRelativeQuantity(reply.answer, with: spoken),
                        policy.scopedVoiceEdits.correctingElapsedTime(reply.answer, with: spoken),
                        policy.checkedHistoryEdits.restoringAssignment(reply.answer, transcripts: spoken, history: history),
                        policy.checkedHistoryEdits.correctingReturnItinerary(reply.answer, transcripts: spoken),
                        policy.packingListCheck.removingFootwear(from: reply.answer, latest: latest)?.after,
                    ].compactMap { $0 }
                    if checked.count == 1, let answer = checked.first {
                        return VoiceRouteClient.Reply(answer: answer, finishReason: reply.finishReason,
                                                      seconds: reply.seconds, toolCalls: reply.toolCalls)
                    }
                }
                if let closing, count == nil, !restrictsPronouns {
                    return closing.restoring(reply, constraints: answer.constraints)
                }
                guard restrictsPronouns, policy.containsPersonalPronouns(reply.answer) else { return reply }
                let messages = try policy.pronounRewriteMessages(reply.answer, requiredWordCount: count)
                let revision = try? await client.complete(messages, maxTokens: maxTokens)
                try Task.checkCancellation()
                guard let revision, !revision.incomplete,
                      policy.acceptsPronounRewrite(revision.answer, of: reply.answer, requiredWordCount: count) else { return reply }
                return revision
            }
        }
        var finalMessages = hasAcousticNotes
            ? VoiceAcousticNotes.annotatingMessages(messages, notes: acousticNotes)
            : messages
        let singleTurnConstraints: [VoiceConstraintVerifier.Constraint]
        if conversational, manifest.turns.count == 1, let requestText = messages.last?.content {
            singleTurnConstraints = VoiceConstraintVerifier.detect(in: requestText)
            if !singleTurnConstraints.isEmpty, !finalMessages.isEmpty, finalMessages[0].role == "system" {
                finalMessages[0].content = """
                Follow every formatting, length, keyword, punctuation, casing, and structural instruction in the \
                user's request carefully. Reply directly without preamble.
                """
            } else if client.defaultCompactModel == Gemma4Resources.turboModelId,
                      !finalMessages.isEmpty, finalMessages[0].role == "system", !hasAcousticNotes {
                finalMessages[0].content = Self.singleTurnTurboInstruction
            }
        } else {
            singleTurnConstraints = []
        }
        var current = try await client.complete(finalMessages, maxTokens: maxTokens, tools: manifest.tools, toolChoice: manifest.toolChoice)
        if conversational, manifest.turns.count == 1, singleTurnConstraints.isEmpty,
           client.defaultCompactModel == Gemma4Resources.turboModelId,
           let requestText = messages.last?.content,
           Self.isMultipleChoiceTranscript(requestText),
           let probe = try? await client.probeMultipleChoiceUncertainty(requestText),
           Self.shouldEscalateThinking(probe: probe, directAnswer: current.answer, finishReason: current.finishReason) {
            if let thought = try? await client.complete(
                finalMessages, maxTokens: max(maxTokens, 1536), enableThinking: true
            ), !thought.incomplete, !thought.answer.isEmpty {
                current = thought
            }
        }
        guard conversational, manifest.turns.count == 1, !current.incomplete,
              !singleTurnConstraints.isEmpty, let requestText = messages.last?.content else {
            return current
        }
        var violations = VoiceConstraintVerifier.violations(in: current.answer, for: singleTurnConstraints)
        for _ in 0..<2 where !violations.isEmpty {
            let repairPrompt = VoiceConstraintVerifier.repairMessages(
                request: requestText, draft: current.answer, violations: violations
            )
            let repaired = try? await client.complete(repairPrompt, maxTokens: max(maxTokens, 1280))
            try Task.checkCancellation()
            guard let repaired, !repaired.incomplete else { break }
            let remaining = VoiceConstraintVerifier.violations(in: repaired.answer, for: singleTurnConstraints)
            if remaining.count < violations.count {
                current = repaired
                violations = remaining
            } else {
                break
            }
        }
        return current
    }

    private func repairReplyLength(
        _ reply: VoiceRouteClient.Reply, count: Int?, request: String?, client: VoiceRouteClient, policy: SpokenCorrectionPolicy
    ) async throws -> VoiceRouteClient.Reply {
        guard let count, SpokenCorrectionPolicy.wordCount(reply.answer) != count, let request else { return reply }
        let messages = try policy.wordCountRewriteMessages(reply.answer, request: request, count: count, asList: false)
        let rewritten = try? await client.complete(messages, maxTokens: 128)
        try Task.checkCancellation()
        guard let rewritten else { return reply }
        if !rewritten.incomplete, SpokenCorrectionPolicy.wordCount(rewritten.answer) == count { return rewritten }
        let listMessages = try policy.wordCountRewriteMessages(reply.answer, request: request, count: count, asList: true)
        let revision = try? await client.complete(
            listMessages, maxTokens: 128, responseFormat: OpenAIResponseFormat(type: "json_object")
        ).unpackWordList()
        try Task.checkCancellation()
        guard let revision, SpokenCorrectionPolicy.wordCount(revision.answer) == count else { return reply }
        return revision
    }
}
