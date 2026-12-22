import AVFoundation
import AppKit
import Combine
import Foundation

/// Execution result returned by running `mere.run speech route`.
package struct StudioVoiceRouteExecutionResult: Sendable {
    package let exitCode: Int32
    package let stdout: Data
    package let stderr: String

    package init(exitCode: Int32, stdout: Data, stderr: String) {
        self.exitCode = exitCode
        self.stdout = stdout
        self.stderr = stderr
    }
}

/// Manages interactive multi-turn spoken sessions routed through `mere.run speech route`
/// (hands-free live mic + VAD, Parakeet ASR, compact Gemma 4 + SoundAnalysis/prosody,
/// optional SOV Mixed escalation, linked tools with VoiceToolSession confirmation, and local TTS).
@MainActor
package final class StudioVoiceRouterSession: ObservableObject {
    package typealias RouteRunner = @Sendable (_ arguments: [String], _ apiKey: String?) async throws -> StudioVoiceRouteExecutionResult

    package enum Phase: Equatable {
        case idle
        case startingServer
        case routing
        case failed(String)
    }

    private static let settingsKey = "chat.voiceRouter.settings"

    @Published package var document: StudioVoiceSessionDocument
    @Published package var savedSessions: [StudioVoiceSessionDocument]
    @Published package var settings: StudioVoiceRouterSettings {
        didSet {
            if settings.speakReplies != (settings.speechMode != .muted) {
                settings.speakReplies = settings.speechMode != .muted
                return
            }
            persistSettings()
            liveMic.updateSilenceTimeoutMs(settings.silenceTimeoutMs)
            liveMic.updateAllowHandsFreeBargeIn(settings.allowHandsFreeBargeIn)
        }
    }
    @Published package private(set) var phase: Phase = .idle
    @Published package private(set) var isSpeaking: Bool = false
    @Published package private(set) var isLiveConversationActive: Bool = false
    @Published package private(set) var isHearingSpeech: Bool = false
    @Published package private(set) var inputLevel: Float = 0
    @Published package private(set) var activeTimers: [StudioVoiceActiveTimer] = []
    @Published package private(set) var timerTick: Date = Date()
    @Published package var lastIgnoredNote: String?
    @Published package private(set) var decisionPhase: StudioVoiceDecisionEngine.Phase = .off

    package let liveMic: StudioVoiceLiveMic
    package let decisionEngine = StudioVoiceDecisionEngine()

    private let store: StudioVoiceSessionStore
    private let routeRunner: RouteRunner
    private weak var controller: MereRunController?
    private let synthesizer = AVSpeechSynthesizer()
    private var audioPlayer: AVAudioPlayer?
    private var speechTask: Task<Void, Never>?
    private var liveStartTask: Task<Void, Never>?
    private var timerTask: Task<Void, Never>?
    private var micSubscriptions = Set<AnyCancellable>()

    package init(
        controller: MereRunController? = nil,
        store: StudioVoiceSessionStore = StudioVoiceSessionStore(),
        routeRunner: RouteRunner? = nil
    ) {
        self.controller = controller
        self.store = store
        self.liveMic = StudioVoiceLiveMic(recordingsDirectory: store.recordingsDirectory)
        let loaded = store.loadAll()
        self.savedSessions = loaded
        self.document = loaded.first ?? StudioVoiceSessionDocument()

        var initialSettings = controller?.taskSessions.value(
            for: Self.settingsKey,
            default: StudioVoiceRouterSettings()
        ) ?? StudioVoiceRouterSettings()
        if let serverEndpoint = controller?.localServer.endpoint, !serverEndpoint.isEmpty,
           initialSettings.compactEndpoint == StudioVoiceRouterSettings.defaultCompactEndpoint {
            initialSettings.compactEndpoint = serverEndpoint
        }
        self.settings = initialSettings

        if let routeRunner {
            self.routeRunner = routeRunner
        } else {
            let cliPath = controller?.cliPath ?? ""
            self.routeRunner = { arguments, apiKey in
                let launch = CLIResolver.resolve(customPath: cliPath)
                return try await Self.runCLIProcess(launch: launch, arguments: arguments, apiKey: apiKey)
            }
        }

        liveMic.$isHearingSpeech
            .sink { [weak self] hearing in self?.isHearingSpeech = hearing }
            .store(in: &micSubscriptions)
        liveMic.$inputLevel
            .sink { [weak self] level in self?.inputLevel = level }
            .store(in: &micSubscriptions)
        decisionEngine.$phase
            .sink { [weak self] phase in self?.decisionPhase = phase }
            .store(in: &micSubscriptions)
    }

    deinit {
        speechTask?.cancel()
        liveStartTask?.cancel()
        timerTask?.cancel()
    }

    package var isRouting: Bool { phase == .routing }
    package var isStartingServer: Bool { phase == .startingServer }

    package var pendingAction: StudioVoiceToolSessionState.Pending? {
        document.toolSessionState?.pending
    }

    package var liveStatusText: String {
        if phase == .startingServer { return "Starting local server…" }
        if phase == .routing { return "Routing turn…" }
        if isHearingSpeech { return "Hearing you…" }
        if isSpeaking { return "Speaking…" }
        if isLiveConversationActive { return "Listening…" }
        return "Ready"
    }

    package var errorMessage: String? {
        if case .failed(let message) = phase { return message }
        return liveMic.errorMessage
    }

    package func clearError() {
        if case .failed = phase { phase = .idle }
    }

    /// Syncs the compact endpoint to Studio's active local API server endpoint.
    package func useLocalServerEndpoint() {
        guard let endpoint = controller?.localServer.endpoint, !endpoint.isEmpty else { return }
        settings.compactEndpoint = endpoint
    }

    /// Starts Studio's local API server configured for the selected compact Gemma 4 model.
    @discardableResult
    package func startLocalServerIfNeeded() -> String? {
        guard let server = controller?.localServer else { return nil }
        if server.phase.isServing || server.phase == .starting { return nil }
        var options = server.options
        if options.engine.isBlank || settings.compactModel.hasPrefix("text-chat-gemma4") {
            options.engine = "text-chat-gemma4"
        }
        if !settings.compactModel.isBlank {
            options.model = settings.compactModel
        }
        server.options = options
        settings.compactEndpoint = server.endpoint
        return server.start()
    }

    // MARK: - Live Hands-Free Conversation

    /// Starts continuous hands-free voice chat (auto-starting the local server if needed).
    package func startLiveConversation() {
        guard !isLiveConversationActive, phase != .startingServer else { return }
        clearError()
        stopSpeaking()

        liveStartTask?.cancel()
        liveStartTask = Task { [weak self] in
            guard let self else { return }
            if self.settings.useNeuralTurnDetection {
                let cliPath = self.controller?.cliPath ?? ""
                let decisionID = self.settings.decisionModel
                Task { @MainActor [weak self] in
                    await self?.decisionEngine.start(cliPath: cliPath, modelID: decisionID)
                }
            } else {
                self.decisionEngine.stop()
            }
            if let server = self.controller?.localServer,
               !server.endpoint.isEmpty,
               self.settings.compactEndpoint.trimmingCharacters(in: .whitespacesAndNewlines) == server.endpoint,
               !server.phase.isServing {
                self.phase = .startingServer
                if let startError = self.startLocalServerIfNeeded() {
                    self.phase = .failed(startError)
                    return
                }
                let ready = await self.waitForLocalServerReady(server: server, timeoutSeconds: 45)
                guard !Task.isCancelled else {
                    if self.phase == .startingServer { self.phase = .idle }
                    return
                }
                if !ready {
                    self.phase = .failed("Local server did not become ready on \(server.endpoint). Check Server logs and retry.")
                    return
                }
                self.phase = .idle
            }

            let started = await self.liveMic.start(
                silenceTimeoutMs: self.settings.silenceTimeoutMs,
                allowHandsFreeBargeIn: self.settings.allowHandsFreeBargeIn,
                onBargeIn: { [weak self] in
                    self?.stopSpeaking()
                },
                onUtteranceReady: { [weak self] wavURL in
                    guard let self else { return }
                    Task { @MainActor in
                        await self.submitAudioFile(wavURL, fromLiveMic: true)
                    }
                }
            )
            if started {
                self.isLiveConversationActive = true
            } else if let micError = self.liveMic.errorMessage {
                self.phase = .failed(micError)
            }
        }
    }

    package func stopLiveConversation() {
        liveStartTask?.cancel()
        liveStartTask = nil
        liveMic.stop()
        decisionEngine.stop()
        isLiveConversationActive = false
        if phase == .startingServer {
            phase = .idle
        }
        stopSpeaking()
    }

    package func sendCurrentLiveSpeechNow() {
        liveMic.forceSendCurrentUtterance()
    }

    private func waitForLocalServerReady(server: StudioLocalServer, timeoutSeconds: Double) async -> Bool {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while Date() < deadline && !Task.isCancelled {
            if server.phase.isServing { return true }
            if case .failed = server.phase { return false }
            try? await Task.sleep(for: .milliseconds(250))
        }
        return server.phase.isServing
    }

    // MARK: - Sessions

    package func newSession() {
        stopSpeaking()
        clearError()
        document = StudioVoiceSessionDocument()
    }

    package func selectSession(_ session: StudioVoiceSessionDocument) {
        stopSpeaking()
        clearError()
        document = session
    }

    package func deleteSession(_ session: StudioVoiceSessionDocument) {
        store.delete(id: session.id)
        savedSessions.removeAll { $0.id == session.id }
        if document.id == session.id {
            document = savedSessions.first ?? StudioVoiceSessionDocument()
        }
    }

    // MARK: - Linked Tools Management

    package func toggleTool(id: UUID) {
        guard let index = settings.tools.firstIndex(where: { $0.id == id }) else { return }
        settings.tools[index].isEnabled.toggle()
    }

    package func upsertTool(_ tool: StudioVoiceLinkedTool) {
        if let index = settings.tools.firstIndex(where: { $0.id == tool.id }) {
            settings.tools[index] = tool
        } else {
            settings.tools.append(tool)
        }
    }

    package func deleteTool(id: UUID) {
        settings.tools.removeAll { $0.id == id }
    }

    package func resetBuiltInTools() {
        let custom = settings.tools.filter { !$0.handler.isBuiltIn }
        settings.tools = StudioVoiceLinkedTool.builtInDefaults() + custom
    }

    package func importOpenAITools(from url: URL) throws -> Int {
        let data = try Data(contentsOf: url)
        let schemas = try JSONDecoder().decode([StudioVoiceToolSchema].self, from: data)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var imported = 0
        for schema in schemas {
            let paramsText: String
            if let params = schema.function.parameters,
               let encoded = try? encoder.encode(params) {
                paramsText = String(decoding: encoded, as: UTF8.self)
            } else {
                paramsText = #"{"type":"object","properties":{},"additionalProperties":false}"#
            }
            let linked = StudioVoiceLinkedTool(
                name: schema.function.name,
                description: schema.function.description ?? "Imported voice tool",
                parametersJSON: paramsText,
                isEnabled: true,
                handler: .simulated
            )
            settings.tools.append(linked)
            imported += 1
        }
        return imported
    }

    // MARK: - Pending Action Confirmation (UI Buttons)

    package func confirmPendingAction() async {
        guard let pending = document.toolSessionState?.pending, !pending.calls.isEmpty else { return }
        stopSpeaking()
        document.toolSessionState = StudioVoiceToolSessionState(pending: nil, firstReply: document.toolSessionState?.firstReply ?? "native")
        let executions = await executeToolCalls(pending.calls)
        if !document.turns.isEmpty {
            document.turns[document.turns.count - 1].toolExecutions.append(contentsOf: executions)
        }
        document.updatedAt = Date()
        try? store.save(document)
        upsertSavedSession(document)

        if let summary = spokenSummary(for: executions), shouldSpeakReplies {
            speak(summary)
        }
    }

    package func cancelPendingAction() {
        guard document.toolSessionState?.pending != nil else { return }
        document.toolSessionState = StudioVoiceToolSessionState(pending: nil, firstReply: document.toolSessionState?.firstReply ?? "native")
        document.updatedAt = Date()
        try? store.save(document)
        upsertSavedSession(document)
    }

    // MARK: - Turn Routing

    /// Routes a newly recorded or attached audio file as the next turn in the current conversation.
    package func submitAudioFile(_ audioURL: URL, fromLiveMic: Bool = false) async {
        guard !isRouting else { return }
        stopSpeaking()
        lastIgnoredNote = nil
        phase = .routing
        liveMic.setPausedForRouting(true)
        defer { liveMic.setPausedForRouting(false) }

        var aneDecision: StudioVoiceDecisionResult?
        if fromLiveMic, settings.useNeuralTurnDetection, decisionEngine.phase.isReady {
            let history = document.turns.map { ($0.transcript, $0.reply) }
            if let analysis = await decisionEngine.analyzeTurn(audioPath: audioURL.path, priorTurns: history) {
                aneDecision = analysis
                if analysis.isBystanderSpeech {
                    lastIgnoredNote = String(format: "Ignored side conversation (ANE %.0fms)", analysis.latencyMs)
                    phase = .idle
                    return
                }
                if analysis.isNoResponseNeeded {
                    lastIgnoredNote = String(format: "Ignored background / non-turn audio (ANE %.0fms)", analysis.latencyMs)
                    phase = .idle
                    return
                }
            }
        }

        let activeSchemas = settings.activeToolSchemas
        let useTools = !activeSchemas.isEmpty
        let useToolSession = useTools && settings.toolMode == .safeConfirm

        let priorTurns = document.turns.map { turn in
            let trimmedReply = turn.reply.trimmingCharacters(in: .whitespacesAndNewlines)
            return StudioVoiceRouteManifest.Turn(
                audio: turn.audioPath,
                assistantText: trimmedReply.isEmpty ? nil : trimmedReply,
                transcript: useToolSession ? turn.transcript : nil,
                includeAssistantEntry: true
            )
        }
        let manifest = StudioVoiceRouteManifest(
            turns: priorTurns + [StudioVoiceRouteManifest.Turn(audio: audioURL.path)],
            tools: useTools ? activeSchemas : nil,
            toolChoice: useTools ? "auto" : nil,
            toolSession: useToolSession ? (document.toolSessionState ?? StudioVoiceToolSessionState(firstReply: "native")) : nil
        )

        do {
            let manifestURL = try store.writeManifest(manifest, sessionID: document.id)
            let arguments = StudioVoiceRouterCommand.arguments(manifestPath: manifestURL.path, settings: settings)
            let apiKey = controller?.runtimeAPIKey
            let execution = try await routeRunner(arguments, apiKey)
            guard execution.exitCode == 0 else {
                phase = .failed(formattedFailure(exitCode: execution.exitCode, stderr: execution.stderr))
                return
            }

            let decoded = try JSONDecoder().decode(StudioVoiceRouteOutput.self, from: execution.stdout)
            if useToolSession {
                document.toolSessionState = decoded.toolSession
            }

            let releasedCalls = decoded.reply.toolCalls ?? []
            let executions = releasedCalls.isEmpty ? [] : await executeToolCalls(releasedCalls)
            let proposedCalls = decoded.toolSession?.pending?.calls ?? []

            let transcript = decoded.transcripts.last?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let latestAcousticNote = decoded.acousticNotes?.last.flatMap { $0 }
            let turn = StudioVoiceTurn(
                audioPath: audioURL.path,
                transcript: transcript.isEmpty ? "(No speech detected)" : transcript,
                reply: decoded.reply.answer,
                route: StudioVoiceRouteKind(rawRoute: decoded.route),
                reason: decoded.reason,
                acousticNote: latestAcousticNote,
                compactModel: settings.compactModel,
                transcriptionSeconds: decoded.transcriptionSeconds,
                replySeconds: decoded.reply.seconds,
                totalSeconds: decoded.totalSeconds,
                toolSessionStatus: decoded.toolSessionStatus,
                modelRequests: decoded.modelRequests,
                proposedToolCalls: proposedCalls,
                toolExecutions: executions,
                aneDecision: aneDecision
            )

            document.turns.append(turn)
            if document.turns.count == 1, !transcript.isEmpty {
                document.title = Self.makeSessionTitle(from: transcript)
            }
            document.updatedAt = Date()
            try? store.save(document)
            upsertSavedSession(document)
            phase = .idle

            if shouldSpeakReplies {
                let textToSpeak = spokenReply(for: turn)
                if !textToSpeak.isEmpty {
                    speak(textToSpeak)
                }
            }
        } catch {
            phase = .failed(error.localizedDescription)
        }
    }

    private func executeToolCalls(_ calls: [StudioVoiceToolCall]) async -> [StudioVoiceToolExecutionRecord] {
        var executedSet = Set(document.executedCallIDs)
        var results: [StudioVoiceToolExecutionRecord] = []
        let context = StudioVoiceToolExecutor.Context(
            compactEndpoint: settings.compactEndpoint,
            apiKey: controller?.runtimeAPIKey,
            notesDirectory: store.notesDirectory,
            onStartTimer: { [weak self] label, seconds in
                self?.startCountdownTimer(label: label, durationSeconds: seconds)
            }
        )
        for call in calls {
            guard !executedSet.contains(call.id) else { continue }
            executedSet.insert(call.id)
            document.executedCallIDs.append(call.id)
            let record = await StudioVoiceToolExecutor.execute(
                call: call,
                tools: settings.tools,
                context: context
            )
            results.append(record)
        }
        return results
    }

    // MARK: - Live Timers

    package func startCountdownTimer(label: String, durationSeconds: Int) {
        let timer = StudioVoiceActiveTimer(
            label: label,
            durationSeconds: durationSeconds,
            endsAt: Date().addingTimeInterval(TimeInterval(durationSeconds))
        )
        activeTimers.append(timer)
        ensureTimerTickerRunning()
    }

    package func cancelTimer(id: UUID) {
        activeTimers.removeAll { $0.id == id }
        if activeTimers.isEmpty {
            timerTask?.cancel()
            timerTask = nil
        }
    }

    private func ensureTimerTickerRunning() {
        guard timerTask == nil else { return }
        timerTask = Task { [weak self] in
            while let self, !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                let now = Date()
                self.timerTick = now
                let finished = self.activeTimers.filter { $0.remainingSeconds(at: now) <= 0 }
                if !finished.isEmpty {
                    self.activeTimers.removeAll { $0.remainingSeconds(at: now) <= 0 }
                    NSSound.beep()
                    if self.shouldSpeakReplies, let first = finished.first {
                        self.speak("Your \(first.label) timer is done.")
                    }
                }
                if self.activeTimers.isEmpty {
                    self.timerTask = nil
                    break
                }
            }
        }
    }

    // MARK: - Neural Local TTS + System Fallback

    private var shouldSpeakReplies: Bool {
        settings.speechMode != .muted
    }

    private func spokenReply(for turn: StudioVoiceTurn) -> String {
        if !turn.toolExecutions.isEmpty, let summary = spokenSummary(for: turn.toolExecutions) {
            return summary
        }
        if turn.toolSessionStatus == "awaiting_confirmation", !turn.proposedToolCalls.isEmpty {
            let names = turn.proposedToolCalls.map { $0.function.name.replacingOccurrences(of: "_", with: " ") }
            return "Ready to run \(names.joined(separator: " and ")). Say yes to confirm, or tell me what to change."
        }
        return turn.reply
    }

    private func spokenSummary(for executions: [StudioVoiceToolExecutionRecord]) -> String? {
        let parts = executions.map(\.output).filter { !$0.isEmpty }
        guard !parts.isEmpty else { return nil }
        return parts.joined(separator: " ")
    }

    package func speak(_ text: String) {
        stopSpeaking()
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return }

        let mode = settings.speechMode
        if mode == .muted { return }

        if mode == .autoNeuralThenSystem {
            let endpoint = settings.compactEndpoint
            let apiKey = controller?.runtimeAPIKey
            let ttsModel = settings.ttsModel.trimmingCharacters(in: .whitespacesAndNewlines)
            isSpeaking = true
            liveMic.setAssistantSpeaking(true)
            speechTask = Task { [weak self] in
                guard let self else { return }
                if let wavData = await Self.synthesizeLocalNeuralSpeech(
                    text: cleaned,
                    endpoint: endpoint,
                    model: ttsModel.isEmpty ? nil : ttsModel,
                    apiKey: apiKey
                ), !Task.isCancelled {
                    self.playAudioData(wavData, fallbackText: cleaned)
                } else if !Task.isCancelled {
                    self.speakWithSystemVoice(cleaned)
                }
            }
        } else {
            speakWithSystemVoice(cleaned)
        }
    }

    private func playAudioData(_ data: Data, fallbackText: String) {
        do {
            let player = try AVAudioPlayer(data: data)
            player.prepareToPlay()
            guard player.play() else {
                speakWithSystemVoice(fallbackText)
                return
            }
            self.audioPlayer = player
            self.isSpeaking = true
            self.liveMic.setAssistantSpeaking(true)
            speechTask = Task { [weak self] in
                while let self, !Task.isCancelled {
                    try? await Task.sleep(for: .milliseconds(120))
                    if self.audioPlayer?.isPlaying != true {
                        self.audioPlayer = nil
                        self.isSpeaking = false
                        self.liveMic.setAssistantSpeaking(false)
                        break
                    }
                }
            }
        } catch {
            speakWithSystemVoice(fallbackText)
        }
    }

    private func speakWithSystemVoice(_ text: String) {
        guard !text.isEmpty else { return }
        let utterance = AVSpeechUtterance(string: text)
        synthesizer.speak(utterance)
        isSpeaking = true
        liveMic.setAssistantSpeaking(true)
        speechTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(200))
            while let self, !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(120))
                if !self.synthesizer.isSpeaking {
                    self.isSpeaking = false
                    self.liveMic.setAssistantSpeaking(false)
                    break
                }
            }
        }
    }

    package func stopSpeaking() {
        speechTask?.cancel()
        speechTask = nil
        if audioPlayer?.isPlaying == true {
            audioPlayer?.stop()
        }
        audioPlayer = nil
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }
        isSpeaking = false
        liveMic.setAssistantSpeaking(false)
    }

    private struct SpeechSynthesisPayload: Encodable {
        let model: String?
        let input: String
        let responseFormat: String

        private enum CodingKeys: String, CodingKey {
            case model, input
            case responseFormat = "response_format"
        }
    }

    private static func synthesizeLocalNeuralSpeech(
        text: String,
        endpoint: String,
        model: String?,
        apiKey: String?
    ) async -> Data? {
        guard let base = URL(string: endpoint),
              let url = URL(string: "/v1/audio/speech", relativeTo: base) else {
            return nil
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 12
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        request.httpBody = try? JSONEncoder().encode(
            SpeechSynthesisPayload(model: model, input: text, responseFormat: "wav")
        )
        guard let (data, response) = try? await URLSession.shared.data(for: request),
              let http = response as? HTTPURLResponse,
              (200..<300).contains(http.statusCode),
              data.count > 44 else {
            return nil
        }
        return data
    }

    // MARK: - Helpers

    private func formattedFailure(exitCode: Int32, stderr: String) -> String {
        let detail = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        if (detail.contains("transcription_unavailable") || detail.contains("Could not transcribe")),
           let server = controller?.localServer,
           !server.endpoint.isEmpty,
           settings.compactEndpoint.trimmingCharacters(in: .whitespacesAndNewlines) == server.endpoint,
           !server.phase.isServing {
            if server.phase == .starting {
                return "Local server is still starting on \(server.endpoint). Wait for Local Server Ready, then retry."
            }
            return "Local server is stopped on \(server.endpoint). Click Start Voice Chat or Start Server so Parakeet ASR and \(settings.compactModel) are running."
        }
        return detail.isEmpty ? "speech route exited with code \(exitCode)." : detail
    }

    private func persistSettings() {
        controller?.taskSessions.set(settings, for: Self.settingsKey)
    }

    private func upsertSavedSession(_ session: StudioVoiceSessionDocument) {
        if let index = savedSessions.firstIndex(where: { $0.id == session.id }) {
            savedSessions[index] = session
        } else {
            savedSessions.insert(session, at: 0)
        }
        savedSessions.sort { $0.updatedAt > $1.updatedAt }
    }

    package static func makeSessionTitle(from transcript: String) -> String {
        let collapsed = transcript.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        if collapsed.count <= 44 { return collapsed }
        return String(collapsed.prefix(41)).trimmingCharacters(in: .whitespaces) + "…"
    }

    private static func runCLIProcess(
        launch: MereRunLaunch,
        arguments: [String],
        apiKey: String?
    ) async throws -> StudioVoiceRouteExecutionResult {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let process = Process()
                process.executableURL = launch.executableURL
                var processArgs = launch.processArguments(for: arguments)
                if case .executable(let url) = launch, url.path == "/usr/bin/env" {
                    processArgs = ["mere.run"] + processArgs
                }
                process.arguments = processArgs
                var env = ProcessInfo.processInfo.environment
                if let apiKey, !apiKey.isEmpty {
                    env["MERERUN_API_KEY"] = apiKey
                }
                process.environment = env

                let stdoutPipe = Pipe()
                let stderrPipe = Pipe()
                process.standardOutput = stdoutPipe
                process.standardError = stderrPipe

                do {
                    try process.run()
                    final class DataBox: @unchecked Sendable { var data = Data() }
                    let stdoutBox = DataBox()
                    let stderrBox = DataBox()
                    let readGroup = DispatchGroup()
                    readGroup.enter()
                    DispatchQueue.global(qos: .userInitiated).async {
                        stdoutBox.data = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
                        readGroup.leave()
                    }
                    readGroup.enter()
                    DispatchQueue.global(qos: .userInitiated).async {
                        stderrBox.data = stderrPipe.fileHandleForReading.readDataToEndOfFile()
                        readGroup.leave()
                    }
                    readGroup.wait()
                    process.waitUntilExit()
                    let stderrText = String(decoding: stderrBox.data, as: UTF8.self)
                    continuation.resume(returning: StudioVoiceRouteExecutionResult(
                        exitCode: process.terminationStatus,
                        stdout: stdoutBox.data,
                        stderr: stderrText
                    ))
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }
}
