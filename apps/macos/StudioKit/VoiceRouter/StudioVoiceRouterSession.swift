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

/// Manages multi-turn spoken sessions routed through `mere.run speech route`
/// (Parakeet ASR + compact Gemma 4 + macOS SoundAnalysis/prosody + optional SOV Mixed fallback).
@MainActor
package final class StudioVoiceRouterSession: ObservableObject {
    package typealias RouteRunner = @Sendable (_ arguments: [String], _ apiKey: String?) async throws -> StudioVoiceRouteExecutionResult

    package enum Phase: Equatable {
        case idle
        case routing
        case failed(String)
    }

    private static let settingsKey = "chat.voiceRouter.settings"

    @Published package var document: StudioVoiceSessionDocument
    @Published package var savedSessions: [StudioVoiceSessionDocument]
    @Published package var settings: StudioVoiceRouterSettings {
        didSet { persistSettings() }
    }
    @Published package private(set) var phase: Phase = .idle
    @Published package private(set) var isSpeaking: Bool = false

    private let store: StudioVoiceSessionStore
    private let routeRunner: RouteRunner
    private weak var controller: MereRunController?
    private let synthesizer = NSSpeechSynthesizer()
    private var speechMonitorTask: Task<Void, Never>?

    package init(
        controller: MereRunController? = nil,
        store: StudioVoiceSessionStore = StudioVoiceSessionStore(),
        routeRunner: RouteRunner? = nil
    ) {
        self.controller = controller
        self.store = store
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
    }

    deinit {
        speechMonitorTask?.cancel()
    }

    package var isRouting: Bool { phase == .routing }

    package var errorMessage: String? {
        if case .failed(let message) = phase { return message }
        return nil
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

    /// Routes a newly recorded or attached audio file as the next turn in the current conversation.
    package func submitAudioFile(_ audioURL: URL) async {
        guard !isRouting else { return }
        stopSpeaking()
        phase = .routing

        let priorTurns = document.turns.map { turn in
            let trimmedReply = turn.reply.trimmingCharacters(in: .whitespacesAndNewlines)
            return StudioVoiceRouteManifest.Turn(
                audio: turn.audioPath,
                assistantText: trimmedReply.isEmpty ? nil : trimmedReply,
                includeAssistantEntry: true
            )
        }
        let manifest = StudioVoiceRouteManifest(
            turns: priorTurns + [StudioVoiceRouteManifest.Turn(audio: audioURL.path)]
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
                totalSeconds: decoded.totalSeconds
            )

            document.turns.append(turn)
            if document.turns.count == 1, !transcript.isEmpty {
                document.title = Self.makeSessionTitle(from: transcript)
            }
            document.updatedAt = Date()
            try? store.save(document)
            upsertSavedSession(document)
            phase = .idle

            if settings.speakReplies, !turn.reply.isEmpty {
                speak(turn.reply)
            }
        } catch {
            phase = .failed(error.localizedDescription)
        }
    }

    package func speak(_ text: String) {
        stopSpeaking()
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return }
        isSpeaking = synthesizer.startSpeaking(cleaned)
        speechMonitorTask = Task { [weak self] in
            while let self, !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(150))
                if !self.synthesizer.isSpeaking {
                    self.isSpeaking = false
                    break
                }
            }
        }
    }

    package func stopSpeaking() {
        speechMonitorTask?.cancel()
        speechMonitorTask = nil
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking()
        }
        isSpeaking = false
    }

    private func formattedFailure(exitCode: Int32, stderr: String) -> String {
        let detail = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        if detail.contains("transcription_unavailable"),
           let server = controller?.localServer,
           !server.endpoint.isEmpty,
           settings.compactEndpoint.trimmingCharacters(in: .whitespacesAndNewlines) == server.endpoint,
           !server.phase.isServing {
            if server.phase == .starting {
                return "Local server is still starting on \(server.endpoint). Wait for Local Server Ready, then retry."
            }
            return "Local server is stopped on \(server.endpoint). Click Start Server in the top bar so Parakeet ASR and \(settings.compactModel) are running, then try again."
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
                    var stdoutData = Data()
                    var stderrData = Data()
                    let readGroup = DispatchGroup()
                    readGroup.enter()
                    DispatchQueue.global(qos: .userInitiated).async {
                        stdoutData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
                        readGroup.leave()
                    }
                    readGroup.enter()
                    DispatchQueue.global(qos: .userInitiated).async {
                        stderrData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
                        readGroup.leave()
                    }
                    readGroup.wait()
                    process.waitUntilExit()
                    let stderrText = String(decoding: stderrData, as: UTF8.self)
                    continuation.resume(returning: StudioVoiceRouteExecutionResult(
                        exitCode: process.terminationStatus,
                        stdout: stdoutData,
                        stderr: stderrText
                    ))
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }
}
